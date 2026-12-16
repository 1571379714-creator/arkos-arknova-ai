package game

import (
	"fmt"
	"slices"
	"strings"
)

type GameOptions struct {
	PlayMode           string   `json:"playMode,omitempty"`
	RulesProfile       string   `json:"rulesProfile"`
	Peaceful           bool     `json:"peaceful"`
	Ruleset            string   `json:"ruleset"`
	ActionCards        string   `json:"actionCards,omitempty"`
	PromoPacks         []string `json:"promoPacks,omitempty"`
	MapMode            string   `json:"mapMode"`
	Maps               []string `json:"maps"`
	MapPool            []string `json:"mapPool"`
	AllowDuplicateMaps bool     `json:"allowDuplicateMaps"`
}

func NormalizeOptions(in GameOptions, players int) (GameOptions, error) {
	if in.PlayMode != "" && in.PlayMode != "early-access" {
		return in, fmt.Errorf("未知游玩模式")
	}
	if players < 1 || players > 4 {
		return in, fmt.Errorf("玩家数必须为1–4")
	}
	if in.Ruleset == "" {
		in.Ruleset = "base"
	}
	if in.Ruleset != "base" && in.Ruleset != "marine" {
		return in, fmt.Errorf("未知规则集")
	}
	in.PromoPacks = slices.Clone(in.PromoPacks)
	slices.Sort(in.PromoPacks)
	for i, pack := range in.PromoPacks {
		if pack != "arcade" && pack != "dice-tower-2024" {
			return in, fmt.Errorf("未知推广卡包 %q", pack)
		}
		if i > 0 && in.PromoPacks[i-1] == pack {
			return in, fmt.Errorf("不能重复启用推广卡包 %q", pack)
		}
	}
	if len(in.PromoPacks) == 0 {
		in.PromoPacks = nil
	}
	if in.ActionCards == "" {
		in.ActionCards = "base"
	}
	if in.ActionCards != "base" && in.ActionCards != "draft" {
		return in, fmt.Errorf("行动卡模式须为基础卡或海洋轮抽")
	}
	if in.ActionCards == "draft" && (in.Ruleset != "marine" || players < 2) {
		return in, fmt.Errorf("行动卡轮抽只开放2–4人海洋世界")
	}
	if in.RulesProfile == "" {
		in.RulesProfile = "bga"
	}
	if in.RulesProfile != "bga" && in.RulesProfile != "publisher" {
		return in, fmt.Errorf("结算依据必须为BGA比赛平台或出版社规则")
	}
	if in.MapMode == "" {
		in.MapMode = "chosen"
	}
	if in.MapMode != "chosen" && in.MapMode != "random" {
		return in, fmt.Errorf("地图分配方式必须为自选或随机")
	}
	in.Maps = append([]string{}, in.Maps...)
	in.MapPool = append([]string{}, in.MapPool...)
	check := func(id string) (string, error) {
		id = strings.ToUpper(strings.TrimSpace(id))
		d, ok := mapDefinition(id)
		if !ok {
			return "", fmt.Errorf("地图 %s 尚无已核对的几何数据", id)
		}
		return d.ID, nil
	}
	if in.MapMode == "chosen" {
		if len(in.Maps) == 0 {
			for i := 0; i < players; i++ {
				in.Maps = append(in.Maps, "0")
			}
		}
		if len(in.Maps) != players {
			return in, fmt.Errorf("须为每个席位指定一张地图")
		}
		for i, id := range in.Maps {
			v, err := check(id)
			if err != nil {
				return in, err
			}
			in.Maps[i] = v
		}
	} else {
		if len(in.MapPool) == 0 {
			in.MapPool = []string{"0", "A"}
		}
		seen := map[string]bool{}
		for i, id := range in.MapPool {
			v, err := check(id)
			if err != nil {
				return in, err
			}
			if seen[v] {
				return in, fmt.Errorf("随机地图池不能重复列入同一地图")
			}
			seen[v] = true
			in.MapPool[i] = v
		}
		slices.Sort(in.MapPool)
		if !in.AllowDuplicateMaps && len(in.MapPool) < players {
			return in, fmt.Errorf("不重复随机需要至少 %d 张候选地图", players)
		}
		in.Maps = nil
	}
	return in, nil
}

// Early access is a named, deliberately bounded match profile. It does not
// bypass unfinished combinations in the reducer or certify the entire game.
func ValidateEarlyAccess(o GameOptions, players int) error {
	if o.PlayMode != "early-access" || players < 2 || players > 4 || (o.Ruleset != "base" && o.Ruleset != "marine") || o.RulesProfile != "bga" {
		return fmt.Errorf("目前支持2–4人、基础版或海洋世界完整牌池、基础行动卡或海洋轮抽、标准或和平模式和BGA结算依据；未明确裁定处采用已公示训练规则")
	}
	if o.ActionCards != "" && o.ActionCards != "base" && o.ActionCards != "draft" || o.ActionCards == "draft" && o.Ruleset != "marine" {
		return fmt.Errorf("基础行动卡可用于两种版本；海洋轮抽只用于海洋世界")
	}
	ids := o.Maps
	if o.MapMode == "random" {
		ids = o.MapPool
		if len(ids) == 0 || !o.AllowDuplicateMaps && len(ids) < players {
			return fmt.Errorf("随机地图池不足")
		}
	} else if o.MapMode != "chosen" || len(ids) != players {
		return fmt.Errorf("须为每位玩家指定地图")
	}
	for _, id := range ids {
		if _, ok := mapDefinition(id); !ok {
			return fmt.Errorf("地图 %s 尚未接入", id)
		}
	}
	return nil
}

func NewConfigured(names []string, seed uint64, options GameOptions) (*State, error) {
	return NewConfiguredForReplay(names, seed, options, InitialReputation)
}

// NewConfiguredForReplay preserves a recorded setup epoch; ordinary callers use NewConfigured.
func NewConfiguredForReplay(names []string, seed uint64, options GameOptions, initialReputation int) (*State, error) {
	o, err := NormalizeOptions(options, len(names))
	if err != nil {
		return nil, err
	}
	s, err := newRulesetWithInitialReputation(names, seed, o.Ruleset, o.ActionCards == "draft", initialReputation, o.PromoPacks)
	if err != nil {
		return nil, err
	}
	s.Options = o
	pool := append([]string{}, o.MapPool...)
	for i := range s.Players {
		id := ""
		if o.MapMode == "chosen" {
			id = o.Maps[i]
		} else {
			index := s.random(len(pool))
			id = pool[index]
			if !o.AllowDuplicateMaps {
				pool = append(pool[:index], pool[index+1:]...)
			}
		}
		p := &s.Players[i]
		p.Enclosures = nil
		if err = ApplyMap(p, id); err != nil {
			return nil, err
		}
		if o.ActionCards != "draft" && specialFor(p).ID == "lagoon" {
			if err = s.lagoonPerson(p); err != nil {
				return nil, err
			}
			for j := range s.Pending {
				if s.Pending[j].Player == i && s.Pending[j].Kind == "keep" {
					s.Pending[j].Count = len(p.Hand) - 4
					s.Pending[j].Reason = "环礁湖：初始协会事务员搜寻人物赞助商后弃 4 张，可弃搜来的牌"
				}
			}
		}
		s.log(fmt.Sprintf("%s 使用地图 %s", p.Name, id))
	}
	if o.ActionCards == "draft" {
		s.beginActionDraft()
	}
	return s, nil
}
