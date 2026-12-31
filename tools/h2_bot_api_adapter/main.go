package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"
)

func main() {
	host := flag.String("host", "127.0.0.1", "HTTP bind address (loopback recommended)")
	port := flag.Int("port", 18910, "HTTP bind port")
	preset := flag.String("preset", "h2-balanced", "Strategy preset: legacy-full | h2-fast | h2-balanced | h2-strong")
	limit := flag.Int("limit", 16, "Max ranked recommendations requested from Go policy")
	logFallbacks := flag.Bool("log-fallbacks", true, "Log non-exact fallback decisions to stderr")
	flag.Parse()

	adapter, err := NewAdapter(*preset, *limit, *logFallbacks)
	if err != nil {
		log.Fatalf("[h2-adapter] init failed: %v", err)
	}

	addr := fmt.Sprintf("%s:%d", *host, *port)
	srv := &http.Server{
		Addr:              addr,
		Handler:           NewHTTPHandler(adapter),
		ReadHeaderTimeout: 10 * time.Second,
	}

	stop := make(chan os.Signal, 1)
	signal.Notify(stop, os.Interrupt, syscall.SIGTERM)
	go func() {
		<-stop
		snap, _ := json.Marshal(adapter.Telemetry())
		log.Printf("[h2-adapter] shutting down; telemetry=%s", string(snap))
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = srv.Shutdown(ctx)
	}()

	log.Printf("[h2-adapter] listening on http://%s (preset=%s, available=%v)",
		addr, adapter.DefaultPreset(), adapter.AvailablePresetNames())
	if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		log.Fatalf("[h2-adapter] server error: %v", err)
	}
}
