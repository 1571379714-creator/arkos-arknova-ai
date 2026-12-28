package game

import "testing"

func TestMigrationProfileDefaultsToBGAAndRejectsUnknownRuleProfile(t *testing.T) {
	o, err := NormalizeOptions(GameOptions{}, 2)
	if err != nil || o.RulesProfile != "bga" {
		t.Fatal("BGA must be default", o, err)
	}
	if _, err := NormalizeOptions(GameOptions{RulesProfile: "approximate"}, 2); err == nil {
		t.Fatal("accepted unknown rules")
	}
}
func TestNewTunnelAfterAquariumUsesBGAFamilyFirstConstructionRule(t *testing.T) {
	for _, profile := range []string{"bga", "publisher"} {
		for _, oldKind := range []string{"small_aquarium", "large_aquarium"} {
			s := sponsorScene(t, "279")
			s.Options.RulesProfile = profile
			p := &s.Players[0]
			p.Enclosures = []Enclosure{{ID: 1, Kind: oldKind, Cells: []Hex{{0, 2}, {1, 1}}, Spaces: map[string]int{}}}
			s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "sponsors", Cards: []string{"279"}, Cells: []Hex{{0, 0}, {0, 1}}})
			s = resolveGains(t, s)
			hasWindow := s.Resolution.Input != nil && s.Resolution.Input.Kind == "migration"
			if hasWindow != (profile == "publisher") {
				t.Fatal("wrong migration profile for shared family", profile, oldKind)
			}
			if !s.Players[0].BuiltSpecialFamilies["aquarium"] {
				t.Fatal("lost construction history")
			}
		}
	}
}
func TestBGALaterAquariumDoesNotDependOnOldCapacityOrAdjacency(t *testing.T) {
	for _, oldKind := range []string{"small_aquarium", "tunnel"} {
		s := sponsorScene(t)
		p := &s.Players[0]
		p.Enclosures = []Enclosure{{ID: 1, Kind: oldKind, Cells: []Hex{{0, 0}, {0, 1}}, Spaces: map[string]int{}}}
		p.Money = 60
		setAction(p, "build", 5, true)
		// Find a legal new large aquarium, then actually pay and place it.
		probe := *p
		probe.Enclosures = append([]Enclosure{}, p.Enclosures...)
		if err := seedAquarium(&probe, "large_aquarium", 1, 1); err != nil {
			t.Fatal(err)
		}
		cells := probe.Enclosures[len(probe.Enclosures)-1].Cells
		s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "build", Buildings: []Building{{Kind: "large_aquarium", Cells: cells}}})
		if s.Resolution != nil && s.Resolution.MigrationDestination != 0 {
			t.Fatal("empty older family member must still block later migration", oldKind)
		}
		if s.Players[0].Money != 50 {
			t.Fatal("normal construction cost changed")
		}
	}
}
