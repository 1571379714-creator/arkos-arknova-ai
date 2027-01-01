package main

import (
	"arknova.training/internal/game"
	"arknova.training/internal/livepolicy"
	"arknova.training/internal/ppolive"
	"arknova.training/internal/server"
	"arknova.training/pkg/legacyfull"
	"arknova.training/pkg/p21a"
	"context"
	"errors"
	"flag"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"syscall"
	"time"
)

func main() {
	addr := flag.String("addr", "127.0.0.1:18787", "HTTP address")
	saves := flag.String("saves", "saves", "private save directory")
	web := flag.String("web", "web/build", "static frontend directory")
	assets := flag.String("assets", "assets-local", "optional local card images")
	bot := flag.String("bot", "legacy-full", "legacy-full, released-H, p13-adapter or p21a-adapter")
	modelDir := flag.String("model-dir", "research/verification-p19a", "directory containing executable P13 weights/H/map features")
	selfplayRoot := flag.String("selfplay-root", "", "optional synthetic selfplay journals, separate from human saves")
	resumeBots := flag.Bool("resume-bots", false, "automatically resume saved bot rooms at startup")
	maintenance := flag.Bool("maintenance", false, "temporarily reject mutations until local verification releases maintenance")
	ppoDir := flag.String("ppo-live", "", "optional frozen PPO live adapter, map0/draft only")
	ppoPython := flag.String("ppo-python", "F:/OpenAI/Documents/Codex/.venvs/arkppo/Scripts/python.exe", "PPO inference interpreter")
	pyPython := flag.String("py-python", "F:/OpenAI/Documents/Codex/.venvs/arkppo/Scripts/python.exe", "Python engine worker interpreter")
	pyWorker := flag.String("py-worker", "", "path to py_room_worker.py")
	defaultEngine := flag.String("default-engine", "go", "engine for new rooms when unspecified (go or python)")
	botDelay := flag.Duration("bot-delay", 350*time.Millisecond, "delay between bot decisions")
	flag.Parse()

	_, listenPort, _ := net.SplitHostPort(*addr)
	if listenPort == "" {
		listenPort = "18796"
	}
	backendID := "arkos-2.0-" + listenPort

	game.P03Configure(true) // frozen P03 cache with defensive copies, configured before workers
	var advisor server.BotAdvisor
	info := server.BotInfo{ID: "released-H", Name: "内置启发式 H"}
	switch *bot {
	case "legacy-full":
		advisor = legacyfull.Advice
		info = server.BotInfo{
			ID:      legacyfull.Version,
			Name:    "legacy-full（R3 / R8）",
			Source:  "frozen R8 strategy; current live rules",
			SHA256:  legacyfull.Identity(),
			Warning: "启发式策略，无在线学习；2–4人均使用legacy-full。旧评测使用起始声望0；官方起始声望1已修正，修正后棋力尚未重新评测。",
		}
	case "released-H":
	case "p21a-adapter":
		model, e := p21a.NewPolicy(filepath.Join(*modelDir, "weights_p21a_zeroh.json"), filepath.Join(*modelDir, "p06b_map_catalog_25.json"), filepath.Join(*modelDir, "H.json"))
		if e != nil {
			log.Fatal(e)
		}
		advisor = model.Advice
		info = server.BotInfo{ID: "p21a-guarded-adapter-v1", Name: "P21-A 接入版", SHA256: model.Hash, Warning: "依赖H候选；双人普通行动P21-A，轮抽/效果及3–4人为H；未验证棋力提升。"}
	case "p13-adapter":
		model, e := livepolicy.Load(filepath.Join(*modelDir, "weights_p13a.json"), filepath.Join(*modelDir, "H.json"), filepath.Join(*modelDir, "p06b_map_catalog_25.json"))
		if e != nil {
			log.Fatal(e)
		}
		advisor = model.Advice
		info = server.BotInfo{ID: "p13-observation-adapter-v1", Name: "P13-A 可执行接入版", Source: *modelDir, SHA256: model.Hash, Warning: "P19-A没有对应实现，生成式成绩未采信；双人为P13接入版，3–4人为H；未声明棋力提升。"}
	default:
		log.Fatal("unsupported bot: ", *bot)
	}

	var u180Eligible func(server.BotContext, int) (bool, string, error)
	var u180Advisor server.ContextBotAdvisor
	var u180Client *ppolive.Client
	if *ppoDir != "" {
		portLabel := "独立 " + listenPort + " 后端"
		if listenPort != "18796" {
			portLabel = "正式 " + listenPort + " 对战服后端"
		}
		info = server.BotInfo{
			ID:      "arkos-2.2-1.80b-and-arkos-2.2-universal",
			Name:    "Arkos 2.2（1.80B v21_fp 全25图含推广 · MacroSearch v10）/ Arkos 2.2 Universal 600M（v21u_fp + V_obs v2 · MacroSearch v10 / v10-MP · 多人/基础/和平）",
			SHA256:  "arkos22-180b-and-u22-600m-v10-clean-" + listenPort,
			Warning: portLabel + "：双人海洋轮抽全 25 图标准局自动路由至 Arkos 2.2 (1.80B v21_fp, enc_v21) + MacroSearch v10 (v10-Light/Fast/Pro/Apex · SemanticSubStrat + DynamicSC) + 零泄密 V_obs v2；其余 3–4 人及基础/非轮抽/和平局自动路由至 Arkos 2.2 Universal 600M (v21u_fp, enc_v21u + RT-62 零泄密 V_obs v2) + MacroSearch v10 (2P) / v10-MP (3P/4P 1-ply)；支持训练期 .coop_locks 自动 CPU 安全降级。",
		}
		// RT-32: Verify legacy go-u180 binaries actually exist before advertising u180Ready=true!
		obsExe := filepath.Join(*ppoDir, "live-observe.exe")
		polPy := filepath.Join(*ppoDir, "policy_worker.py")
		if fi1, e1 := os.Stat(obsExe); e1 == nil && !fi1.IsDir() {
			if fi2, e2 := os.Stat(polPy); e2 == nil && !fi2.IsDir() {
				u180Client = ppolive.New(*ppoDir, *ppoPython)
				defer u180Client.Close()
				u180Eligible = u180Client.Eligible
				u180Advisor = u180Client.Advice
			}
		}
	}

	app, e := server.NewStaging(server.StagingConfig{
		BackendID:     backendID,
		Saves:         *saves,
		Web:           *web,
		Assets:        *assets,
		Advisor:       advisor,
		Info:          info,
		ResumeBots:    false,
		BotDelay:      *botDelay,
		PyPython:      *pyPython,
		PyWorkerPath:  *pyWorker,
		DefaultEngine: *defaultEngine,
		U180Eligible:  u180Eligible,
		U180Advisor:   u180Advisor,
	})
	if e != nil {
		log.Fatal(e)
	}
	defer app.Close()

	if *resumeBots {
		app.SetMaintenance(*maintenance)
		app.ResumeBotRooms()
	}
	if *selfplayRoot != "" {
		if e = app.EnableSelfPlay(*selfplayRoot); e != nil {
			log.Fatal(e)
		}
	}
	app.SetMaintenance(*maintenance)

	srv := &http.Server{
		Addr:              *addr,
		Handler:           app,
		ReadHeaderTimeout: 10 * time.Second,
		IdleTimeout:       90 * time.Second,
	}
	_, port, _ := net.SplitHostPort(*addr)
	log.Printf("Ark Nova staging server: http://%s/play (card reference: http://localhost:%s/table)", *addr, port)

	sigCh := make(chan os.Signal, 2)
	signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM)
	errCh := make(chan error, 1)
	go func() {
		errCh <- srv.ListenAndServe()
	}()

	select {
	case sig := <-sigCh:
		log.Printf("Shutting down on signal %v", sig)
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = srv.Shutdown(ctx)
		_ = app.Close()
		if u180Client != nil {
			u180Client.Close()
		}
	case err := <-errCh:
		if err != nil && !errors.Is(err, http.ErrServerClosed) {
			log.Fatal(err)
		}
	}
}
