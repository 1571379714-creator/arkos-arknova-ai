//go:build js && wasm

package main

import (
	"bytes"
	"context"
	"encoding/json"
	"log"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"syscall/js"
	"time"

	"arknova.training/internal/game"
	"arknova.training/internal/server"
	"arknova.training/pkg/heuristicv2"
	"arknova.training/pkg/legacyfull"
)

const storageKey = "arknova-wasm-rooms-v1"

type persistResult struct {
	ok      bool
	warning string
}

var (
	persistMu      sync.Mutex
	persistAcks    = map[int64]chan persistResult{}
	nextPersistSeq atomic.Int64

	reqMu      sync.Mutex
	reqCancels = map[int]context.CancelFunc{}

	subsMu      sync.Mutex
	subUnsubs   = map[int]func(){}
	subPending  = map[int]bool{}
	subCanceled = map[int]bool{}
)

func loadInitialRooms() (map[string][]byte, error) {
	out := map[string][]byte{}
	snap := js.Global().Get("__arknovaInitialRooms")
	if !snap.IsUndefined() && !snap.IsNull() && snap.Type() == js.TypeObject {
		keys := js.Global().Get("Object").Call("keys", snap)
		for i := 0; i < keys.Length(); i++ {
			k := keys.Index(i).String()
			v := snap.Get(k)
			if v.Type() == js.TypeString && v.String() != "" {
				out[k] = []byte(v.String())
			}
		}
		return out, nil
	}
	// Legacy direct fallback when running outside wasm-bridge.js snapshot injection.
	ls := js.Global().Get("localStorage")
	if ls.IsUndefined() || ls.IsNull() {
		return out, nil
	}
	raw := ls.Call("getItem", storageKey)
	if raw.IsNull() || raw.IsUndefined() || raw.String() == "" {
		return out, nil
	}
	var m map[string]string
	if err := json.Unmarshal([]byte(raw.String()), &m); err != nil {
		return out, nil
	}
	for k, v := range m {
		out[k] = []byte(v)
	}
	return out, nil
}

// saveRoomWriteThrough persists a room via timed write-through ACK in Worker mode,
// or synchronous localStorage in main-thread fallback mode. It ALWAYS returns nil so
// QuotaExceededError or background-tab timer throttling never rolls back legal moves
// (HTTP 500) or deadlocks room.Lock().
func saveRoomWriteThrough(code string, data []byte) error {
	updatedAt := time.Now().UnixMilli()

	// Worker mode: send {type:'persist', seqId, code, data, updatedAt} and await
	// persistAck with a bounded 2-second timer.
	workerPersist := js.Global().Get("__arknovaWorkerPersist")
	if workerPersist.Type() == js.TypeFunction {
		seqID := nextPersistSeq.Add(1)
		ch := make(chan persistResult, 1)
		persistMu.Lock()
		persistAcks[seqID] = ch
		persistMu.Unlock()

		invoked := false
		func() {
			defer func() {
				if r := recover(); r != nil {
					log.Printf("wasm persist invoke panic (room %s): %v", code, r)
				}
			}()
			workerPersist.Invoke(int(seqID), code, string(data), float64(updatedAt))
			invoked = true
		}()

		if !invoked {
			persistMu.Lock()
			delete(persistAcks, seqID)
			persistMu.Unlock()
			return nil
		}

		timer := time.NewTimer(2 * time.Second)
		defer timer.Stop()
		select {
		case res := <-ch:
			if !res.ok && res.warning != "" {
				log.Printf("wasm persist non-fatal warning (room %s): %s", code, res.warning)
			}
		case <-timer.C:
			persistMu.Lock()
			delete(persistAcks, seqID)
			persistMu.Unlock()
			log.Printf("wasm persist ACK timeout after 2s (room %s, seq %d); continuing in memory", code, seqID)
		}
		return nil
	}

	// Main-thread fallback mode (typeof Worker === 'undefined'): direct synchronous write.
	mainPersist := js.Global().Get("__arknovaMainPersist")
	if mainPersist.Type() == js.TypeFunction {
		defer func() { _ = recover() }()
		mainPersist.Invoke(code, string(data), float64(updatedAt))
		return nil
	}

	// Direct localStorage fallback if bridge helpers are absent.
	ls := js.Global().Get("localStorage")
	if ls.IsUndefined() || ls.IsNull() {
		return nil
	}
	m := map[string]string{}
	raw := ls.Call("getItem", storageKey)
	if !raw.IsNull() && !raw.IsUndefined() && raw.String() != "" {
		_ = json.Unmarshal([]byte(raw.String()), &m)
	}
	m[code] = string(data)
	encoded, err := json.Marshal(m)
	if err != nil {
		return nil
	}
	defer func() { _ = recover() }()
	ls.Call("setItem", storageKey, string(encoded))
	return nil
}

func emitFetchRes(reqID, status int, headers js.Value, body, errStr string) {
	cb := js.Global().Get("__arknovaWorkerFetchRes")
	if cb.Type() == js.TypeFunction {
		cb.Invoke(reqID, status, headers, body, errStr)
	}
}

func emitWsMsg(subID int, data string) {
	cb := js.Global().Get("__arknovaWorkerWsMsg")
	if cb.Type() == js.TypeFunction {
		cb.Invoke(subID, data)
	}
}

func emitWsError(subID int, errStr string) {
	cb := js.Global().Get("__arknovaWorkerWsError")
	if cb.Type() == js.TypeFunction {
		cb.Invoke(subID, errStr)
	}
}

func wasmYield() {
	time.Sleep(time.Millisecond)
}

func registerOfflinePresets(app *server.Server) {
	status := heuristicv2.ModeMaskStatus()
	app.SetH2HealthMeta(status.ModeMask, status.WeightsSHA256)

	for _, cfg := range heuristicv2.Presets() {
		preset := cfg.ID
		isDefault := preset == heuristicv2.PresetH2Balanced
		info := server.BotPresetInfo{
			ID:          string(preset),
			Name:        cfg.NameZh,
			NameEn:      cfg.NameEn,
			Description: cfg.DescriptionZh,
			DescEn:      cfg.DescriptionEn,
			Default:     isDefault,
		}
		if !cfg.IsLegacy {
			info.ModeMask = status.ModeMask
			info.WeightsSHA = status.WeightsSHA256
		}
		app.RegisterBotPreset(server.RegisteredBot{
			Info: info,
			Advise: func(ctx context.Context, st *game.State, viewer, limit int, lang string) (game.Advice, error) {
				if err := ctx.Err(); err != nil {
					return game.Advice{}, err
				}
				return heuristicv2.AdviceWithContext(ctx, st, viewer, limit, preset, lang)
			},
			Analyze: func(ctx context.Context, st *game.State, viewer int, actual game.Command, lang string) (server.StepAnalysisResult, error) {
				res, err := heuristicv2.AnalyzeStep(ctx, st, viewer, actual, preset, lang)
				if err != nil {
					return server.StepAnalysisResult{}, err
				}
				return server.StepAnalysisResult{
					Best:   res.Best,
					Actual: res.Actual,
					Method: res.Method,
				}, nil
			},
		})
	}
	app.SetDefaultBotPreset(string(heuristicv2.PresetH2Balanced))
	app.SetAnalysisDefaultPreset(string(heuristicv2.PresetH2Fast))
}

func main() {
	game.P03Configure(true)
	status := heuristicv2.ModeMaskStatus()
	info := server.BotInfo{
		ID:      heuristicv2.Version + "-wasm",
		Name:    "Arkos-H2 WASM 策略引擎",
		Source:  "Pure Go WebAssembly (Web Worker, -tags fastclone, zero backend, zero weight download)",
		SHA256:  heuristicv2.Identity(heuristicv2.PresetH2Balanced),
		Warning: "纯浏览器静态版在 Web Worker 中运行完整规则引擎与 Arkos-H2 策略（免下载、零卡顿）；如需体验满血神经网络 Arkos 2.0 / 2.2，请按 GitHub 仓库说明本地运行。",
	}
	if status.WeightsSHA256 != "" && info.SHA256 == "" {
		info.SHA256 = status.WeightsSHA256
	}
	defaultAdvisor := func(st *game.State, viewer, limit int) (game.Advice, error) {
		return heuristicv2.Advice(st, viewer, limit)
	}
	_ = legacyfull.Version // keep legacyfull reference explicit for baseline parity
	app, err := server.NewOfflineWasm(defaultAdvisor, info, loadInitialRooms, saveRoomWriteThrough)
	if err != nil {
		log.Fatalf("init offline wasm server: %v", err)
	}
	app.SetYieldHook(wasmYield)
	registerOfflinePresets(app)

	// Single persistent JS dispatcher: zero per-request or per-subscription js.FuncOf leaks.
	dispatchFn := js.FuncOf(func(this js.Value, args []js.Value) any {
		if len(args) < 1 {
			return nil
		}
		op := args[0].String()
		switch op {
		case "fetch":
			if len(args) < 6 {
				return nil
			}
			reqID := args[1].Int()
			method := args[2].String()
			path := args[3].String()
			headersVal := args[4]
			bodyStr := ""
			if !args[5].IsNull() && !args[5].IsUndefined() {
				bodyStr = args[5].String()
			}
			headers := map[string]string{}
			if !headersVal.IsNull() && !headersVal.IsUndefined() && headersVal.Type() == js.TypeObject {
				keys := js.Global().Get("Object").Call("keys", headersVal)
				for i := 0; i < keys.Length(); i++ {
					k := keys.Index(i).String()
					headers[k] = headersVal.Get(k).String()
				}
			}

			ctx, cancel := context.WithCancel(context.Background())
			reqMu.Lock()
			reqCancels[reqID] = cancel
			reqMu.Unlock()

			go func() {
				defer func() {
					reqMu.Lock()
					delete(reqCancels, reqID)
					reqMu.Unlock()
					cancel()
					if r := recover(); r != nil {
						log.Printf("wasm fetch panic (%s %s): %v", method, path, r)
						if ctx.Err() == nil {
							hdr := js.Global().Get("Object").New()
							hdr.Set("Content-Type", "application/json")
							emitFetchRes(reqID, 500, hdr, `{"error":"wasm internal panic"}`, "")
						}
					}
				}()

				req, err := http.NewRequestWithContext(ctx, method, "http://wasm.local"+path, bytes.NewReader([]byte(bodyStr)))
				if err != nil {
					if ctx.Err() == nil {
						emitFetchRes(reqID, 0, js.Null(), "", err.Error())
					}
					return
				}
				req.RemoteAddr = "127.0.0.1:0"
				for k, v := range headers {
					if strings.EqualFold(k, "Origin") {
						continue
					}
					req.Header.Set(k, v)
				}
				rec := httptest.NewRecorder()
				app.ServeHTTP(rec, req)
				if ctx.Err() != nil {
					return
				}
				res := rec.Result()
				respHeaders := js.Global().Get("Object").New()
				for k, vals := range res.Header {
					if len(vals) > 0 {
						respHeaders.Set(k, vals[0])
					}
				}
				emitFetchRes(reqID, res.StatusCode, respHeaders, rec.Body.String(), "")
			}()

		case "abort":
			if len(args) < 2 {
				return nil
			}
			reqID := args[1].Int()
			reqMu.Lock()
			cancel, ok := reqCancels[reqID]
			if ok {
				delete(reqCancels, reqID)
			}
			reqMu.Unlock()
			if ok && cancel != nil {
				cancel()
			}

		case "subscribe":
			if len(args) < 4 {
				return nil
			}
			subID := args[1].Int()
			code := args[2].String()
			token := args[3].String()

			subsMu.Lock()
			if subCanceled[subID] {
				delete(subCanceled, subID)
				subsMu.Unlock()
				return nil
			}
			subPending[subID] = true
			subsMu.Unlock()

			go func() {
				unsub, err := app.Subscribe(code, token, func(data []byte) {
					emitWsMsg(subID, string(data))
				})
				subsMu.Lock()
				delete(subPending, subID)
				canceled := subCanceled[subID]
				if canceled {
					delete(subCanceled, subID)
				}
				if err == nil && !canceled {
					subUnsubs[subID] = unsub
				}
				subsMu.Unlock()

				if err != nil {
					if !canceled {
						emitWsError(subID, err.Error())
					}
					return
				}
				if canceled && unsub != nil {
					unsub()
				}
			}()

		case "unsubscribe":
			if len(args) < 2 {
				return nil
			}
			subID := args[1].Int()
			subsMu.Lock()
			unsub, active := subUnsubs[subID]
			if active {
				delete(subUnsubs, subID)
			} else if subPending[subID] {
				subCanceled[subID] = true
			}
			subsMu.Unlock()
			if active && unsub != nil {
				unsub()
			}

		case "persistAck":
			if len(args) < 4 {
				return nil
			}
			seqID := int64(args[1].Int())
			ok := args[2].Bool()
			warning := args[3].String()
			persistMu.Lock()
			ch, exists := persistAcks[seqID]
			if exists {
				delete(persistAcks, seqID)
			}
			persistMu.Unlock()
			if exists && ch != nil {
				select {
				case ch <- persistResult{ok: ok, warning: warning}:
				default:
				}
			}
		}
		return nil
	})
	js.Global().Set("__arknovaWasmDispatch", dispatchFn)

	// Resume any restored bot rooms AFTER registering the dispatcher so persistAck
	// can never deadlock during boot.
	app.ResumeBotRooms()

	if cb := js.Global().Get("__arknovaWorkerReady"); cb.Type() == js.TypeFunction {
		cb.Invoke()
	} else if cb := js.Global().Get("__arknovaWasmOnReady"); cb.Type() == js.TypeFunction {
		cb.Invoke()
	}
	select {}
}
