package game

import (
	"crypto/sha256"
	"embed"
	"encoding/json"
	"fmt"
	"strings"
	"sync"
)

//go:embed data/cards.json data/reference.json data/deck-base.json data/deck-marine.json data/maps.json data/game-options.json
var content embed.FS

// Replays depend on reducer and scenario code as well as card facts. Embed the
// source at compile time so a development rebuild cannot silently replay an old
// log with different setup order or changed rules under the same major version.
//
//go:embed *.go
var ruleSources embed.FS
var fingerprintOnce sync.Once
var rulesFingerprint string
var catalog []Card
var cardsByID map[string]Card

func init() {
	b, e := content.ReadFile("data/cards.json")
	if e != nil {
		panic(e)
	}
	if e = json.Unmarshal(b, &catalog); e != nil {
		panic(e)
	}
	cardsByID = map[string]Card{}
	for _, c := range catalog {
		if _, ok := cardsByID[c.ID]; ok {
			panic("duplicate card " + c.ID)
		}
		cardsByID[c.ID] = c
		for _, e := range c.Effects {
			if !contains([]string{"money", "appeal", "reputation", "conservation", "income", "discount", "x", "draw", "pack", "iconic", "posturing", "sprint", "hunter"}, e.Op) {
				panic("unsupported effect " + e.Op)
			}
		}
	}
}
func Catalog() []Card { return catalog }
func Reference() json.RawMessage {
	b, err := content.ReadFile("data/reference.json")
	if err != nil {
		panic(err)
	}
	return json.RawMessage(b)
}

func AssembledDeck(set string) (json.RawMessage, error) {
	if set != "base" && set != "marine" {
		return nil, fmt.Errorf("未知原版规则集 %q", set)
	}
	b, err := content.ReadFile("data/deck-" + set + ".json")
	return json.RawMessage(b), err
}

// This gate is deliberately independent of card identity completeness. A full
// list of real cards is not proof that their interactions match the board game.
func CompetitiveReady() bool { return false }
func ContentHash() string {
	fingerprintOnce.Do(func() {
		h := sha256.New()
		for _, item := range []struct {
			fs   embed.FS
			path string
		}{{content, "data"}, {ruleSources, "."}} {
			entries, err := item.fs.ReadDir(item.path)
			if err != nil {
				panic(err)
			}
			for _, entry := range entries {
				if entry.IsDir() || strings.HasSuffix(entry.Name(), "_test.go") {
					continue
				}
				path := entry.Name()
				if item.path != "." {
					path = item.path + "/" + path
				}
				b, err := item.fs.ReadFile(path)
				if err != nil {
					panic(err)
				}
				fmt.Fprintf(h, "%s\x00%d\x00", path, len(b))
				h.Write(b)
			}
		}
		rulesFingerprint = fmt.Sprintf("%x", h.Sum(nil))
	})
	return rulesFingerprint
}
func Lookup(id string) (Card, bool) { c, ok := cardsByID[id]; return c, ok }
func BaseProjects() []Project {
	// Selection, player-count blocking and real project metrics must be wired
	// together before admitting a match. Never create a substitute project.
	return []Project{}
}
func Coverage() []string {
	return []string{
		"完整原版对应卡组位于 /cards，包含基础版及海洋世界，牌号与来源分别记录。没有原创替代牌。",
		"2–4人基础版及海洋世界对局已开放，25张地图可自选或随机，支持标准攻击与和平模式；海洋世界可轮抽变体行动卡或使用基础五张行动卡。",
		"已有身份验证、私密投影、WebSocket 推送、保存和确定性事件重放；这不代表全规则引擎已经实现。",
		"变体行动卡含20张、I/II共40面。部分交互采用公示的暂定训练规则；正常整局验证不代表全部组合与BGA一致性认证。",
	}
}

// RuleOptionsData reports observed public configuration facts, not engine support.
func RuleOptionsData() json.RawMessage {
	b, err := content.ReadFile("data/game-options.json")
	if err != nil {
		panic(err)
	}
	return b
}
