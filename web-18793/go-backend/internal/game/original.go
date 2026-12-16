package game

import (
	"encoding/json"
	"fmt"
	"sort"
	"sync"
)

// OriginalCard identifies a particular rules edition, not just a physical ID.
// Marine Worlds reprints replace earlier definitions with the same printed ID.
type OriginalCard struct {
	Key       string          `json:"key"`
	ID        string          `json:"id"`
	Set       string          `json:"set"`
	PromoPack string          `json:"promoPack,omitempty"`
	Kind      string          `json:"kind"`
	Name      string          `json:"name"`
	Facts     json.RawMessage `json:"facts"`
	Engine    struct {
		Status string `json:"status"`
		Reason string `json:"reason"`
	} `json:"engine"`
}
type OriginalLibrary struct {
	SchemaVersion int            `json:"schemaVersion"`
	Cards         []OriginalCard `json:"cards"`
	Actions       []OriginalCard `json:"actions"`
}

func OriginalLibraryData() (OriginalLibrary, error) {
	var out OriginalLibrary
	err := json.Unmarshal(Reference(), &out)
	return out, err
}

var promoCards = sync.OnceValue(func() []OriginalCard {
	library, err := OriginalLibraryData()
	if err != nil {
		panic(err)
	}
	var out []OriginalCard
	for _, card := range library.Cards {
		if card.Set == "promo" {
			out = append(out, card)
		}
	}
	return out
})

// OriginalDeck resolves replacements before shuffling. The action variants are
// a separate draft supply, never zoo cards shuffled into the draw pile.
func OriginalDeck(set string) ([]OriginalCard, error) {
	if set != "base" && set != "marine" {
		return nil, fmt.Errorf("未知原版规则集 %q", set)
	}
	library, err := OriginalLibraryData()
	if err != nil {
		return nil, err
	}
	index := map[string]OriginalCard{}
	for _, edition := range []string{"base", "marine"} {
		if edition == "marine" && set == "base" {
			break
		}
		seen := map[string]bool{}
		for _, c := range library.Cards {
			if c.Set != edition {
				continue
			}
			key := c.Kind + ":" + c.ID
			if seen[key] {
				return nil, fmt.Errorf("规则集 %s 内重复牌号 %s", edition, key)
			}
			seen[key] = true
			index[key] = c
		}
	}
	out := make([]OriginalCard, 0, len(index))
	for _, c := range index {
		out = append(out, c)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Kind == out[j].Kind {
			return out[i].ID < out[j].ID
		}
		return out[i].Kind < out[j].Kind
	})
	return out, nil
}

type RuleBlocker struct {
	Key    string `json:"key"`
	Reason string `json:"reason"`
}
type RulesetAudit struct {
	Set           string        `json:"set"`
	CardCount     int           `json:"cardCount"`
	VerifiedCount int           `json:"verifiedCount"`
	Ready         bool          `json:"ready"`
	Blockers      []RuleBlocker `json:"blockers"`
}

func AuditRuleset(set string) (RulesetAudit, error) {
	a := RulesetAudit{Set: set, Blockers: []RuleBlocker{}}
	cards, err := OriginalDeck(set)
	if err != nil {
		return a, err
	}
	a.CardCount = len(cards)
	for _, c := range cards {
		// A client or a modified JSON file cannot self-certify a handler. Runtime
		// verification is held in the compiled implementation, initially empty.
		if handlerVerified(c.Key) {
			a.VerifiedCount++
		} else {
			a.Blockers = append(a.Blockers, RuleBlocker{c.Key, c.Engine.Reason})
		}
	}
	a.Blockers = append(a.Blockers, RuleBlocker{"global:timing", "完整时序、官方地图、回合及终局组合尚未通过一致性验收"})
	a.Ready = len(a.Blockers) == 0
	return a, nil
}
func handlerVerified(key string) bool { return false }

// RequireVerified prevents a partial implementation from producing a plausible
// but incorrect result. Call this before mutating state or enqueueing triggers.
func RequireVerified(key string) error {
	if !handlerVerified(key) {
		return fmt.Errorf("规则 %s 尚未完成原版一致性验收", key)
	}
	return nil
}
