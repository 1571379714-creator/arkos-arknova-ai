package main

import (
	"encoding/json"
	"io"
	"net/http"
	"strings"

	"arknova.training/internal/game"
)

// NewHTTPHandler creates the HTTP mux exposing GET /health, GET /stats, and POST /choose_action.
func NewHTTPHandler(adapter *Adapter) http.Handler {
	mux := http.NewServeMux()

	healthHandler := func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		h2Status := currentH2Status()
		writeJSON(w, http.StatusOK, map[string]any{
			"ok":                true,
			"service":           "h2_bot_api_adapter",
			"default_preset":    adapter.DefaultPreset(),
			"presets":           adapter.PresetNames(),
			"available_presets": adapter.AvailablePresetNames(),
			"fast_clone":        game.FastCloneEnabled(),
			"build_tags":        game.BuildTags(),
			"h2ModeMask":        h2Status.ModeMask,
			"h2_status":         h2Status,
			"zero_leakage":      true,
			"telemetry":         adapter.Telemetry(),
		})
	}

	mux.HandleFunc("/health", healthHandler)
	mux.HandleFunc("/stats", healthHandler)
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/" && r.Method == http.MethodGet {
			healthHandler(w, r)
			return
		}
		writeJSONError(w, http.StatusNotFound, "not found: "+r.URL.Path)
	})

	mux.HandleFunc("/choose_action", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeJSONError(w, http.StatusMethodNotAllowed, "POST required")
			return
		}
		defer r.Body.Close()
		body, err := io.ReadAll(io.LimitReader(r.Body, 16<<20))
		if err != nil {
			writeJSONError(w, http.StatusBadRequest, "failed to read request body: "+err.Error())
			return
		}
		var req ChooseActionRequest
		dec := json.NewDecoder(strings.NewReader(string(body)))
		dec.UseNumber()
		if err := dec.Decode(&req); err != nil {
			writeJSONError(w, http.StatusBadRequest, "invalid JSON payload: "+err.Error())
			return
		}
		resp, err := adapter.ChooseAction(r.Context(), &req)
		if err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, resp)
	})

	return mux
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	b, err := json.Marshal(v)
	if err != nil {
		http.Error(w, `{"ok":false,"error":"json marshal failure"}`, http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(code)
	_, _ = w.Write(b)
}

func writeJSONError(w http.ResponseWriter, code int, msg string) {
	writeJSON(w, code, map[string]any{
		"ok":    false,
		"error": msg,
	})
}
