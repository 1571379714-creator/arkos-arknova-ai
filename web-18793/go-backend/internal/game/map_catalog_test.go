package game

import (
	"encoding/json"
	"testing"
)

func TestAllPublishedMapConfigurationsLoadWithoutDroppingUnknownEffects(t *testing.T) {
	ids := []string{"A", "0", "1", "2", "3", "4", "5", "6", "7", "8", "1a", "2a", "3a", "4a", "5a", "6a", "7a", "8a", "9", "10", "11", "12", "13", "14", "T1"}
	var maps []MapDefinition
	if err := json.Unmarshal(MapData(), &maps); err != nil {
		t.Fatal(err)
	}
	if len(maps) != len(ids) {
		t.Fatalf("expected the 25 published map identities, got %d", len(maps))
	}
	for _, id := range ids {
		t.Run(id, func(t *testing.T) {
			s, err := NewConfigured([]string{"甲", "乙", "丙", "丁"}, 641, GameOptions{Ruleset: "marine", Maps: []string{id, id, id, id}})
			if err != nil {
				t.Fatal(err)
			}
			for _, p := range s.Players {
				if p.MapID != id || len(boardFor(&p)) != 58 {
					t.Fatal("chosen map lost across setup")
				}
			}
			if id == "13" && (len(s.Players[0].Enclosures) != 1 || len(s.Players[0].Enclosures[0].Cells) != 2 || s.Players[0].Enclosures[0].Animal != "") {
				t.Fatal("Drawing Board starts with an empty two-space enclosure")
			}
		})
	}
	d, _ := mapDefinition("12")
	if !d.ProjectBonuses[3].Immediate[0].CountAll {
		t.Fatal("Animal Magnet lost its ALL quantity")
	}
	s := mapped(t, "12")
	s.Resolution = &Resolution{Player: 0, Action: "association", Phase: "main"}
	es, err := s.mapEffects("动物磁铁", d.ProjectBonuses[3].Immediate, "")
	if err != nil || len(es) != 1 || es[0].Op != "animal_magnet" {
		t.Fatal("all-animal target lost", err, es)
	}
	if _, err = s.mapEffects("未支持数量", []MapEffect{{Op: "gain", CountAll: true}}, ""); err == nil {
		t.Fatal("unknown ALL quantity must not become a zero gain")
	}
}

func TestMapEffectRejectsUnrecognizedQuantity(t *testing.T) {
	var e MapEffect
	if err := json.Unmarshal([]byte(`{"op":"gain","count":"unrecognized"}`), &e); err == nil {
		t.Fatal("unknown quantity accepted")
	}
}
