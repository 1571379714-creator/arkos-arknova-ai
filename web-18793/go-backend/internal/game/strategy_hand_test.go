package game

import (
	"reflect"
	"sort"
	"testing"
)

func TestStrategyLargeDiscardCanKeepBestEarlyCards(t *testing.T) {
	s := mapped(t, "0")
	p := &s.Players[0]
	p.Hand = nil
	for _, c := range Catalog() {
		d, err := s.definition(c.ID)
		if err == nil && d.Kind == "animal" {
			p.Hand = append(p.Hand, c.ID)
		}
	}
	sort.Slice(p.Hand, func(i, j int) bool { return strategyCardValue(s, p, p.Hand[i]) > strategyCardValue(s, p, p.Hand[j]) })
	p.Hand = p.Hand[:20]
	before := append([]string{}, p.Hand...)
	best := p.Hand[:3]
	oldCouldKeep := false
	for _, discard := range strategySelections(p.Hand, 17, 80) {
		if !contains(discard, best[0]) && !contains(discard, best[1]) && !contains(discard, best[2]) {
			oldCouldKeep = true
		}
	}
	if oldCouldKeep {
		t.Fatal("fixture does not expose prefix truncation")
	}
	found := false
	choices := strategyHandSelections(s, p, 17, 80, false)
	for _, discard := range choices {
		if len(discard) != 17 {
			t.Fatal("invalid discard count")
		}
		if !contains(discard, best[0]) && !contains(discard, best[1]) && !contains(discard, best[2]) {
			found = true
		}
	}
	if !found || len(choices) > 80 || !reflect.DeepEqual(before, p.Hand) {
		t.Fatal("valuable early hand lost or input mutated")
	}
}
