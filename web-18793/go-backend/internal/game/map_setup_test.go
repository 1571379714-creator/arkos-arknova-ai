package game

import (
	"encoding/json"
	"reflect"
	"testing"
)

func TestChosenMapAInitialComponentsAndNoSetupRewards(t *testing.T) {
	s, err := NewConfigured([]string{"甲", "乙"}, 88, GameOptions{Maps: []string{"A", "0"}})
	if err != nil {
		t.Fatal(err)
	}
	p := &s.Players[0]
	if len(p.Enclosures) != 2 || p.Enclosures[0].Kind != "enclosure" || len(p.Enclosures[0].Cells) != 3 || p.Enclosures[1].Kind != "kiosk" || p.Money != 25 || p.Reputation != InitialReputation {
		t.Fatal("Map A setup components or free setup effects incorrect")
	}
	if len(s.Players[1].Enclosures) != 0 || len(boardFor(p)) != 58 {
		t.Fatal("map-specific setup lost")
	}
	if err = ValidateBuild(p, []Hex{{1, 3}}, false); err != nil {
		t.Fatal("new building must connect to printed kiosk", err)
	}
}

func TestRandomMapPoolDeterministicAndWithoutReplacement(t *testing.T) {
	o := GameOptions{Ruleset: "marine", MapMode: "random", MapPool: []string{"A", "0"}}
	a, err := NewConfigured([]string{"甲", "乙"}, 771, o)
	if err != nil {
		t.Fatal(err)
	}
	o.MapPool = []string{"0", "A"}
	b, err := NewConfigured([]string{"甲", "乙"}, 771, o)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(a, b) || a.Players[0].MapID == a.Players[1].MapID {
		t.Fatal("seed/pool order or sampling without replacement failed")
	}
	if _, err = NormalizeOptions(o, 4); err == nil {
		t.Fatal("undersized unique random pool accepted")
	}
	o.AllowDuplicateMaps = true
	o.MapPool = []string{"A"}
	c, err := NewConfigured([]string{"甲", "乙", "丙", "丁"}, 881, o)
	if err != nil {
		t.Fatal(err)
	}
	for _, p := range c.Players {
		if p.MapID != "A" || len(p.Enclosures) != 2 {
			t.Fatal("random repeated-map setup incorrect")
		}
	}
	before, _ := json.Marshal(o)
	if _, err = NewConfigured([]string{"甲", "乙"}, 123, o); err != nil {
		t.Fatal(err)
	}
	after, _ := json.Marshal(o)
	if string(before) != string(after) {
		t.Fatal("normalization mutated caller options")
	}
}

func TestUnknownMapsCannotBecomeGuessedBoards(t *testing.T) {
	if _, err := NewConfigured([]string{"甲", "乙"}, 3, GameOptions{Maps: []string{"invented", "0"}}); err == nil {
		t.Fatal("unknown map silently became a different board")
	}
}
