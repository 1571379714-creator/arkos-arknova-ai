package game

import (
	"encoding/json"
	"fmt"
	"os"
	"testing"
)

// Opt-in discovery run: finds blocked integrated paths without certifying a
// map by the mere existence of geometry or an isolated effect handler.
func TestMapMatchSurvey(t *testing.T) {
	path := os.Getenv("ARKNOVA_MAP_MATCH_SURVEY")
	if path == "" {
		t.Skip("developer integration survey")
	}
	ids := []string{"1", "1a", "2", "2a", "3", "3a", "4", "4a", "5", "5a", "6", "6a", "7", "7a", "8", "8a", "9", "10", "11", "12", "13", "14", "T1"}
	results := []map[string]any{}
	for _, ruleset := range []string{"base", "marine"} {
		for i, id := range ids {
			o := matchOptions()
			o.Ruleset, o.Maps = ruleset, []string{id, id}
			s, err := NewConfigured([]string{"甲", "乙"}, uint64(310+i), o)
			if err != nil {
				t.Fatal(err)
			}
			commands := 0
			failures := []string{}
			for commands < 3000 && s.Phase != "ended" {
				var next *State
				failures = nil
				for _, c := range matchCandidates(s) {
					next, err = Apply(s, c)
					if err == nil {
						break
					}
					if len(failures) < 3 {
						failures = append(failures, err.Error())
					}
				}
				if next == nil {
					break
				}
				s = next
				commands++
			}
			row := map[string]any{"ruleset": ruleset, "map": id, "ended": s.Phase == "ended", "turns": s.Turn, "commands": commands}
			if s.Phase != "ended" {
				row["pending"], row["resolution"], row["errors"] = s.Pending, s.Resolution, failures
			}
			results = append(results, row)
			t.Log(fmt.Sprintf("%s/%s ended=%v commands=%d pending=%v", ruleset, id, s.Phase == "ended", commands, s.Pending))
		}
	}
	b, _ := json.MarshalIndent(results, "", "  ")
	if err := os.WriteFile(path, b, 0600); err != nil {
		t.Fatal(err)
	}
}
