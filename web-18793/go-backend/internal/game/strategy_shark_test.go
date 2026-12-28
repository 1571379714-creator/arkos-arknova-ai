package game

import (
	"encoding/json"
	"os"
	"reflect"
	"testing"
)

// Actor-visible snapshot from seed 3952711669, map T1, turn 108. This is
// a regression fixture, not a resumed match or an added training sample.
func TestStrategySharkStalledTrainingSnapshot(t *testing.T) {
	data, err := os.ReadFile("testdata/strategy_shark_stall.json")
	if err != nil {
		t.Fatal(err)
	}
	var s State
	if err = json.Unmarshal(data, &s); err != nil {
		t.Fatal(err)
	}
	advice, err := StrategyAdvice(&s, 0, 1)
	if err != nil || len(advice.Recommendations) == 0 {
		t.Fatalf("snapshot still stalls: %v %+v", err, advice)
	}
	c := advice.Recommendations[0].Command
	if !reflect.DeepEqual(c.Cards, []string{"526", "535"}) {
		t.Fatal("must select both eligible animals", c)
	}
	next, err := Apply(&s, c)
	if err != nil {
		t.Fatal(err)
	}
	if next.Resolution != nil && next.Resolution.Input != nil && next.Resolution.Input.Kind == "sharkAttack" {
		t.Fatal("shark choice not resolved")
	}
}

func TestStrategySharkAttackCompleteSelections(t *testing.T) {
	for _, tc := range []struct{ reputation, amount, choices int }{{15, 2, 6}, {15, 3, 4}, {15, 4, 1}, {2, 2, 1}, {0, 2, 1}} {
		s := markedScene(t)
		s.Display = []string{"405", "529", "417", "201", "401", "101"}
		s.DisplayMarks = nil
		s.Players[0].Reputation = tc.reputation
		s.Players[0].Appeal = 0
		s.Resolution = &Resolution{Player: 0, Action: "animals", Phase: "main"}
		if err := s.executeEffect(RuntimeEffect{Op: "shark_attack", Source: "546", Amount: tc.amount}); err != nil {
			t.Fatal(err)
		}
		before, _ := json.Marshal(s)
		seen := map[string]bool{}
		for _, c := range strategyCandidates(s, 0) {
			next, err := Apply(s, c)
			if err != nil {
				continue
			}
			if len(c.Cards) != s.Resolution.Input.Count {
				t.Fatal("wrong target count", c)
			}
			key, _ := json.Marshal(c.Cards)
			seen[string(key)] = true
			sum := 0
			for _, id := range c.Cards {
				d, _ := s.definition(id)
				sum += d.Animal.Appeal
			}
			if next.Players[0].Appeal != sum/2 {
				t.Fatal("wrong printed sum reward", c)
			}
		}
		if len(seen) != tc.choices {
			t.Fatalf("rep=%d amount=%d: got %d combinations, want %d", tc.reputation, tc.amount, len(seen), tc.choices)
		}
		advice, err := StrategyAdvice(s, 0, 1)
		if err != nil || len(advice.Recommendations) == 0 {
			t.Fatalf("no shark advice: %v %+v", err, advice)
		}
		if _, err = Apply(s, advice.Recommendations[0].Command); err != nil {
			t.Fatal(err)
		}
		after, _ := json.Marshal(s)
		if !reflect.DeepEqual(before, after) {
			t.Fatal("advice mutated source state")
		}
		hidden := Clone(s)
		hidden.Deck = []string{"418", "419", "420", "421"}
		hidden.Players[1].Hand = []string{"402", "403"}
		other, err := StrategyAdvice(hidden, 0, 1)
		if err != nil || !reflect.DeepEqual(advice.Recommendations[0].Command, other.Recommendations[0].Command) {
			t.Fatal("shark choice depends on hidden identities", err)
		}
	}
}
