package game

import (
	"reflect"
	"testing"
)

func TestEarlyAccessMultiplayerMapsAndRandomPool(t *testing.T) {
	for _, n := range []int{2, 3, 4} {
		names := []string{}
		o := matchOptions()
		o.Maps = nil
		for i := 0; i < n; i++ {
			names = append(names, "园长")
			o.Maps = append(o.Maps, []string{"0", "A"}[i%2])
		}
		if err := ValidateEarlyAccess(o, n); err != nil {
			t.Fatal(err)
		}
		for _, random := range []bool{false, true} {
			if random {
				o.MapMode = "random"
				o.MapPool = []string{"0", "A"}
				o.AllowDuplicateMaps = true
				o.Maps = nil
			}
			a, err := NewConfigured(names, 123, o)
			if err != nil {
				t.Fatal(err)
			}
			if err = ValidateEarlyAccess(a.Options, n); err != nil {
				t.Fatal(err)
			}
			b, err := NewConfigured(names, 123, o)
			if err != nil || !reflect.DeepEqual(a, b) {
				t.Fatal("seed did not reproduce setup", err)
			}
			for i, p := range a.Players {
				if p.Appeal != i || p.Money != 25 || p.Workers != 1 || len(p.Hand) != 8 || len(p.Objectives) != 2 {
					t.Fatal("opening resources", p.ID)
				}
				if p.MapID == "A" {
					if len(p.Enclosures) != 2 || p.Enclosures[0].Animal != "" || p.Enclosures[1].Animal != "" {
						t.Fatal("map A initial buildings")
					}
				} else if p.MapID != "0" || len(p.Enclosures) != 0 {
					t.Fatal("unexpected map")
				}
			}
		}
	}
	for _, n := range []int{1, 5} {
		if ValidateEarlyAccess(matchOptions(), n) == nil {
			t.Fatal("unavailable player count")
		}
	}
	o := matchOptions()
	o.MapMode = "random"
	o.MapPool = []string{"0", "unknown"}
	o.AllowDuplicateMaps = true
	if ValidateEarlyAccess(o, 4) == nil {
		t.Fatal("random pool bypassed map gate")
	}
}

func TestRandomAdvancedMapPoolHonorsExclusionAndUniqueness(t *testing.T) {
	o := matchOptions()
	o.MapMode, o.MapPool, o.AllowDuplicateMaps = "random", []string{"4", "11", "13", "14"}, false
	for seed := uint64(1); seed <= 6; seed++ {
		s, err := NewConfigured([]string{"甲", "乙", "丙", "丁"}, seed, o)
		if err != nil || ValidateEarlyAccess(s.Options, 4) != nil {
			t.Fatal(err)
		}
		again, err := NewConfigured([]string{"甲", "乙", "丙", "丁"}, seed, o)
		if err != nil || !reflect.DeepEqual(s, again) {
			t.Fatal("random setup is not reproducible")
		}
		seen := map[string]bool{}
		for _, p := range s.Players {
			if seen[p.MapID] || !contains(o.MapPool, p.MapID) {
				t.Fatal("map pool or uniqueness ignored", p.MapID)
			}
			seen[p.MapID] = true
		}
	}
}
