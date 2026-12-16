package main

import (
	"arknova.training/internal/game"
	"arknova.training/internal/livepolicy"
	"arknova.training/internal/ppolive"
	"arknova.training/internal/server"
	"arknova.training/pkg/legacyfull"
	"arknova.training/pkg/p21a"
	"flag"
	"log"
	"net"
	"net/http"
	"path/filepath"
	"time"
)

func main() {
	addr := flag.String("addr", "0.0.0.0:8787", "HTTP address")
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
	flag.Parse()
	game.P03Configure(true) // frozen P03 cache with defensive copies, configured before workers
	var advisor server.BotAdvisor
	info := server.BotInfo{ID: "released-H", Name: "内置启发式 H"}
	switch *bot {
	case "legacy-full":
		advisor = legacyfull.Advice
		info = server.BotInfo{ID: legacyfull.Version, Name: "legacy-full（R3 / R8）", Source: "frozen R8 strategy; current live rules", SHA256: legacyfull.Identity(), Warning: "启发式策略，无在线学习；2–4人均使用legacy-full。旧评测使用起始声望0；官方起始声望1已修正，修正后棋力尚未重新评测。"}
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
	if *ppoDir != "" {
		info = server.BotInfo{ID: "ppo-u180-map0-draft-legacy-other", Name: "PPO R4 u180（地图0+轮抽）/ legacy-full（其他）", SHA256: "0e0d4593faec71178e9fb617995a742f60361a0704ade4993144321a49ecb0e7", Warning: "u180冻结权重；map0+draft使用PPO，其他配置保持legacy-full。多人棋力未验证，推理错误不暗中改用H。"}
	}
	app, e := server.NewWithBotRestore(*saves, *web, *assets, advisor, info, false)
	if e != nil {
		log.Fatal(e)
	}
	if *ppoDir != "" {
		client := ppolive.New(*ppoDir, *ppoPython)
		defer client.Close()
		app.SetContextBotAdvisor(client.Advice)
	}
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
	srv := &http.Server{Addr: *addr, Handler: app, ReadHeaderTimeout: 10 * time.Second, IdleTimeout: 90 * time.Second}
	_, port, _ := net.SplitHostPort(*addr)
	log.Printf("Ark Nova card reference: http://localhost:%s/table (LAN: http://<host-IP>:%s/table)", port, port)
	log.Fatal(srv.ListenAndServe())
}
