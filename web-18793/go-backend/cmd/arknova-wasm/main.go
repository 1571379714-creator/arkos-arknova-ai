//go:build js && wasm

package main

import (
	"bytes"
	"encoding/json"
	"log"
	"net/http"
	"net/http/httptest"
	"strings"
	"syscall/js"

	"arknova.training/internal/game"
	"arknova.training/internal/server"
	"arknova.training/pkg/legacyfull"
)

const storageKey = "arknova-wasm-rooms-v1"

func loadFromLocalStorage() (map[string][]byte, error) {
	out := map[string][]byte{}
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

func saveToLocalStorage(code string, data []byte) error {
	ls := js.Global().Get("localStorage")
	if ls.IsUndefined() || ls.IsNull() {
		return nil
	}
	m := map[string]string{}
	raw := ls.Call("getItem", storageKey)
	if !raw.IsNull() && !raw.IsUndefined() && raw.String() != "" {
		_ = json.Unmarshal([]byte(raw.String()), &m)
	}
	// Keep localStorage lean (at most 4 recent offline rooms).
	if len(m) >= 4 {
		if _, exists := m[code]; !exists {
			for k := range m {
				delete(m, k)
				break
			}
		}
	}
	m[code] = string(data)
	encoded, err := json.Marshal(m)
	if err != nil {
		return nil
	}
	// Ignore quota errors cleanly so gameplay is never interrupted.
	defer func() { _ = recover() }()
	ls.Call("setItem", storageKey, string(encoded))
	return nil
}

func main() {
	game.P03Configure(true)
	info := server.BotInfo{
		ID:      legacyfull.Version + "-wasm",
		Name:    "内置 WASM 启发式 AI（legacy-full）",
		Source:  "Pure Go WebAssembly (zero backend, zero weight download)",
		SHA256:  legacyfull.Identity(),
		Warning: "纯浏览器静态版使用内置轻量启发式策略（秒开、零后端）；如需体验 Arkos 1.8 / 1.9 Universal × MacroSearch v4.3-MP 满血神经网络强 AI，请按 GitHub 仓库说明本地运行。",
	}
	app, err := server.NewOfflineWasm(legacyfull.Advice, info, loadFromLocalStorage, saveToLocalStorage)
	if err != nil {
		log.Fatalf("init offline wasm server: %v", err)
	}
	app.ResumeBotRooms()

	js.Global().Set("__arknovaWasmFetch", js.FuncOf(func(this js.Value, args []js.Value) any {
		method := args[0].String()
		path := args[1].String()
		headersVal := args[2]
		bodyStr := ""
		if len(args) > 3 && !args[3].IsNull() && !args[3].IsUndefined() {
			bodyStr = args[3].String()
		}
		headers := map[string]string{}
		if !headersVal.IsNull() && !headersVal.IsUndefined() {
			keys := js.Global().Get("Object").Call("keys", headersVal)
			for i := 0; i < keys.Length(); i++ {
				k := keys.Index(i).String()
				headers[k] = headersVal.Get(k).String()
			}
		}

		handler := js.FuncOf(func(this js.Value, pArgs []js.Value) any {
			resolve := pArgs[0]
			reject := pArgs[1]
			go func() {
				defer func() {
					if r := recover(); r != nil {
						reject.Invoke("wasm internal panic")
					}
				}()
				var bodyReader *bytes.Reader
				if bodyStr != "" {
					bodyReader = bytes.NewReader([]byte(bodyStr))
				} else {
					bodyReader = bytes.NewReader(nil)
				}
				req, err := http.NewRequest(method, "http://wasm.local"+path, bodyReader)
				if err != nil {
					reject.Invoke(err.Error())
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
				res := rec.Result()
				respHeaders := js.Global().Get("Object").New()
				for k, vals := range res.Header {
					if len(vals) > 0 {
						respHeaders.Set(k, vals[0])
					}
				}
				respObj := js.Global().Get("Object").New()
				respObj.Set("status", res.StatusCode)
				respObj.Set("headers", respHeaders)
				respObj.Set("body", rec.Body.String())
				resolve.Invoke(respObj)
			}()
			return nil
		})
		return js.Global().Get("Promise").New(handler)
	}))

	js.Global().Set("__arknovaWasmSubscribe", js.FuncOf(func(this js.Value, args []js.Value) any {
		code := args[0].String()
		token := args[1].String()
		onMessage := args[2]
		handler := js.FuncOf(func(this js.Value, pArgs []js.Value) any {
			resolve := pArgs[0]
			reject := pArgs[1]
			go func() {
				unsub, err := app.Subscribe(code, token, func(data []byte) {
					onMessage.Invoke(string(data))
				})
				if err != nil {
					reject.Invoke(err.Error())
					return
				}
				var unsubJS js.Func
				unsubJS = js.FuncOf(func(this js.Value, _ []js.Value) any {
					unsub()
					return nil
				})
				resolve.Invoke(unsubJS)
			}()
			return nil
		})
		return js.Global().Get("Promise").New(handler)
	}))

	if cb := js.Global().Get("__arknovaWasmOnReady"); cb.Type() == js.TypeFunction {
		cb.Invoke()
	}
	select {}
}
