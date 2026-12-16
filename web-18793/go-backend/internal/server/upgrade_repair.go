package server

import (
	"arknova.training/internal/game"
	"fmt"
	"net/http"
)

// Administrator-approved compensation, stored separately from player commands.
// No HTTP command can create it. It starts at an existing checkpoint and survives
// ordinary undo; historical views before that checkpoint remain unchanged.
type UpgradeRepair struct {
	AtSeq  int    `json:"atSeq"`
	Player int    `json:"player"`
	Name   string `json:"name"`
	Map    string `json:"map"`
	Action string `json:"action"`
	Reason string `json:"reason"`
}

// Read-only local verification. Never exposes credentials, hands or the deck.
func (s *Server) maintenanceState(w http.ResponseWriter, req *http.Request) {
	if !localSelfplayRequest(req, false) {
		sendError(w, 403, fmt.Errorf("维护检查仅允许本机访问"))
		return
	}
	r, err := s.get(req)
	if err != nil {
		sendError(w, 404, err)
		return
	}
	r.Lock()
	defer r.Unlock()
	if r.State == nil {
		sendError(w, 409, fmt.Errorf("对局尚未开始"))
		return
	}
	players := []map[string]any{}
	for i, p := range r.State.Players {
		players = append(players, map[string]any{"seat": i + 1, "name": p.Name, "map": p.MapID, "actions": p.Actions})
	}
	send(w, 200, map[string]any{"room": r.Code, "seq": len(r.Events), "phase": r.State.Phase, "active": r.State.Active, "players": players, "upgradeRepairCount": len(r.UpgradeRepairs)})
}

func applyUpgradeRepairs(rec Record, state *game.State, at int) (*game.State, error) {
	next := state
	copied := false
	for _, repair := range rec.UpgradeRepairs {
		if repair.AtSeq < 0 || repair.AtSeq > len(rec.Events) || repair.Player < 0 || repair.Player >= len(rec.Seats) || repair.Name == "" || repair.Map != "11" || repair.Action != "sponsors" || repair.Reason == "" {
			return nil, fmt.Errorf("管理员升级补偿元数据无效")
		}
		if at < repair.AtSeq {
			continue
		}
		if next == nil || repair.Player >= len(next.Players) {
			return nil, fmt.Errorf("升级补偿缺少玩家状态")
		}
		p := next.Players[repair.Player]
		if p.Name != repair.Name || p.MapID != repair.Map || rec.Seats[repair.Player].Name != repair.Name {
			return nil, fmt.Errorf("升级补偿身份或地图不匹配")
		}
		found := -1
		upgrades := 0
		for i, a := range p.Actions {
			if a.Upgraded {
				upgrades++
			}
			if a.Kind == repair.Action {
				found = i
			}
		}
		if found < 0 {
			return nil, fmt.Errorf("升级补偿找不到目标行动卡")
		}
		if p.Actions[found].Upgraded {
			continue
		}
		if upgrades != 4 || p.Workers < 3 {
			return nil, fmt.Errorf("地图11升级补偿前置不符")
		}
		if !copied {
			next = game.Clone(next)
			copied = true
		}
		next.Players[repair.Player].Actions[found].Upgraded = true
		next.Messages = append(next.Messages, fmt.Sprintf("管理员补偿：%s 的赞助商升为 II（地图11第五次升级缺失；不消耗资源或行动）", repair.Name))
	}
	return next, nil
}
