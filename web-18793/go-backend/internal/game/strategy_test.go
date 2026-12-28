package game

import (
	"encoding/json"
	"fmt"
	"os"
	"reflect"
	"strconv"
	"testing"
	"time"
)

func TestStrategyVisibleInformationAndPurity(t *testing.T) {
	testStrategyVisibleInformationAndPurity(t, StrategyAdvice, EvaluateStrategyCommand)
}

func testStrategyVisibleInformationAndPurity(t *testing.T, advice func(*State, int, int) (Advice, error), evaluate func(*State, int, Command) (StrategyRecommendation, error)) {
	s, err := NewConfigured([]string{"人", "机器人"}, 88, matchOptions())
	if err != nil {
		t.Fatal(err)
	}
	initial, _ := json.Marshal(s)
	a, err := advice(s, 0, 3)
	if err != nil {
		t.Fatal(err)
	}
	after, _ := json.Marshal(s)
	if string(initial) != string(after) {
		t.Fatal("advice mutated private state")
	}
	hidden := Clone(s)
	for i, j := 0, len(hidden.Deck)-1; i < j; i, j = i+1, j-1 {
		hidden.Deck[i], hidden.Deck[j] = hidden.Deck[j], hidden.Deck[i]
	}
	hidden.Seed = 99999
	hidden.Players[1].Hand = []string{"401", "402", "403", "404", "405", "406", "407", "408"}
	hidden.Players[1].Objectives = []string{"001", "002"}
	for i, j := 0, len(hidden.ObjectiveDeck)-1; i < j; i, j = i+1, j-1 {
		hidden.ObjectiveDeck[i], hidden.ObjectiveDeck[j] = hidden.ObjectiveDeck[j], hidden.ObjectiveDeck[i]
	}
	b, err := advice(hidden, 0, 3)
	if err != nil {
		t.Fatal(err)
	}
	ab, _ := json.Marshal(a)
	bb, _ := json.Marshal(b)
	if string(ab) != string(bb) {
		t.Fatal("private unknown identities influenced advice")
	}
	for _, r := range a.Recommendations {
		if _, e := Apply(s, r.Command); e != nil {
			t.Fatalf("advised illegal command: %+v %v", r.Command, e)
		}
	}
	// Also exercise a draw at an ordinary playing decision, where scoring can
	// accidentally inspect the simulated next hand rather than expected draws.
	s.Phase = "playing"
	s.Pending = nil
	hidden = Clone(s)
	hidden.Seed = 987654321
	for i, j := 0, len(hidden.Deck)-1; i < j; i, j = i+1, j-1 {
		hidden.Deck[i], hidden.Deck[j] = hidden.Deck[j], hidden.Deck[i]
	}
	hidden.Players[1].Hand = []string{"401", "402", "403", "404", "405", "406", "407", "408"}
	hidden.Players[1].Objectives = []string{"001", "002"}
	a, err = advice(s, 0, 12)
	if err != nil {
		t.Fatal(err)
	}
	b, err = advice(hidden, 0, 12)
	if err != nil {
		t.Fatal(err)
	}
	ab, _ = json.Marshal(a)
	bb, _ = json.Marshal(b)
	if string(ab) != string(bb) {
		t.Fatal("playing advice read unknown deck or opponent hand")
	}
	c := Command{Kind: "action", Player: 0, Action: "cards", ConfirmTurn: true}
	ra, e := evaluate(s, 0, c)
	if e != nil {
		t.Fatal(e)
	}
	rb, e := evaluate(hidden, 0, c)
	if e != nil {
		t.Fatal(e)
	}
	if !reflect.DeepEqual(ra, rb) {
		t.Fatal("actual-command evaluation read unknown next draw")
	}
}

func TestStrategyDefaultMatchesReleasedPolicy(t *testing.T) {
	s, e := NewConfigured([]string{"人", "机器人"}, 88, matchOptions())
	if e != nil {
		t.Fatal(e)
	}
	for _, playing := range []bool{false, true} {
		if playing {
			s.Phase = "playing"
			s.Pending = nil
		}
		a, e := StrategyAdvice(s, 0, 12)
		if e != nil {
			t.Fatal(e)
		}
		b, e := StrategyPolicyAdvice(s, 0, 12, ReleasedStrategyPolicy())
		if e != nil || !reflect.DeepEqual(a, b) || a.Method != "visible-learned-plan-v1" {
			t.Fatalf("default advice diverged from released policy: %v", e)
		}
		m, v, e := strategyModel(s, 0)
		if e != nil {
			t.Fatal(e)
		}
		for _, recommendation := range a.Recommendations {
			for _, confirm := range []bool{true, false} {
				c := recommendation.Command
				c.ConfirmTurn = confirm
				actual, e := EvaluateStrategyCommand(s, 0, c)
				expected, baselineError := strategyEvaluateWithPolicy(m, v, c, ReleasedStrategyPolicy())
				if (e == nil) != (baselineError == nil) || !reflect.DeepEqual(actual, expected) {
					t.Fatalf("default evaluation diverged from released policy: %v / %v", e, baselineError)
				}
			}
		}
	}
}

func TestStrategyFullMatches(t *testing.T) {
	for _, ruleset := range []string{"base", "marine"} {
		for _, count := range []int{2, 3, 4} {
			t.Run(fmt.Sprintf("%s-%dp", ruleset, count), func(t *testing.T) {
				names, maps := []string{}, []string{}
				for i := 0; i < count; i++ {
					names = append(names, fmt.Sprint(i))
					maps = append(maps, "0")
				}
				o := matchOptions()
				o.Ruleset = ruleset
				o.Maps = maps
				o.Peaceful = false
				if ruleset == "marine" {
					o.ActionCards = "draft"
				}
				seed := uint64(180 + count)
				if raw := os.Getenv("ARKNOVA_STRATEGY_SEED"); raw != "" {
					var e error
					seed, e = strconv.ParseUint(raw, 10, 64)
					if e != nil {
						t.Fatal(e)
					}
				}
				s, err := NewConfigured(names, seed, o)
				if err != nil {
					t.Fatal(err)
				}
				initial := Clone(s)
				commands := []Command{}
				var turnStart *State
				turnStartCommand := 0
				repairs := 0
				started := time.Now()
				adviceTime := time.Duration(0)
				adviceCalls, rejected := 0, 0
				ownTurns := make([]int, count)
				triggerSeat, triggerOwn := -1, 0
				for step := 0; s.Phase != "ended" && step < 3200; step++ {
					if s.Phase == "playing" && len(s.Pending) == 0 && s.Resolution == nil && !s.AwaitingConfirmation && !s.InBreak {
						turnStart = Clone(s)
						turnStartCommand = len(commands)
					}
					who := DecisionPlayer(s)
					adviceStart := time.Now()
					a, e := StrategyAdvice(s, who, 12)
					adviceTime += time.Since(adviceStart)
					adviceCalls++
					if e != nil {
						t.Fatalf("step %d turn %d pending %+v resolution %+v: %v", step, s.Turn, s.Pending, s.Resolution, e)
					}
					if a.NeedsUndo {
						if turnStart == nil || repairs > 8 {
							t.Fatal("repair loop")
						}
						s = Clone(turnStart)
						commands = commands[:turnStartCommand]
						repairs++
						repair, e := StrategyRepairAdvice(s, who)
						if e != nil {
							t.Fatal(e)
						}
						c := repair.Recommendations[0].Command
						next, e := Apply(s, c)
						if e != nil {
							t.Fatal(e)
						}
						s = next
						commands = append(commands, c)
						continue
					}
					var next *State
					var accepted Command
					for _, r := range a.Recommendations {
						next, e = Apply(s, r.Command)
						if e == nil {
							accepted = r.Command
							break
						}
						rejected++
					}
					if next == nil {
						t.Fatalf("all advice rejected step=%d turn=%d pending=%+v resolution=%+v advice=%+v", step, s.Turn, s.Pending, s.Resolution, a)
					}
					if next.Turn > s.Turn {
						ownTurns[s.Active] += next.Turn - s.Turn
					}
					if !s.FinalTriggered && next.FinalTriggered {
						triggerSeat = s.Active
						for i, p := range next.Players {
							if p.Appeal >= ConservationThreshold(p.Conservation) && (i == s.Active || next.FinalLeft == len(next.Players)) {
								triggerSeat = i
								break
							}
						}
						triggerOwn = next.Players[triggerSeat].TurnsTaken
					}
					s = next
					commands = append(commands, accepted)
					if step%500 == 499 {
						t.Logf("progress step=%d turn=%d cp=%d appeal=%d", step, s.Turn, s.Players[0].Conservation, s.Players[0].Appeal)
					}
				}
				if s.Phase != "ended" {
					t.Fatalf("did not finish turn=%d progress=%d/%d pending=%+v", s.Turn, s.Players[0].Appeal, s.Players[0].Conservation, s.Pending)
				}
				for _, c := range commands {
					initial, err = Apply(initial, c)
					if err != nil {
						t.Fatal(err)
					}
				}
				if !reflect.DeepEqual(initial, s) {
					t.Fatal("strategy commands failed deterministic replay")
				}
				t.Logf("seed=%d triggerSeat=%d triggerOwnTurn=%d ownTurns=%v", seed, triggerSeat, triggerOwn, ownTurns)
				t.Logf("turns=%d commands=%d elapsed=%s repairs=%d adviceMean=%s realRejected=%d", s.Turn, len(commands), time.Since(started), repairs, adviceTime/time.Duration(max(1, adviceCalls)), rejected)
				for _, player := range s.Players {
					animals, sponsors := 0, 0
					for _, id := range player.Played {
						definition, err := s.definition(id)
						if err == nil {
							if definition.Kind == "animal" {
								animals++
							}
							if definition.Kind == "sponsor" {
								sponsors++
							}
						}
					}
					t.Logf("seat=%d animals=%d sponsors=%d appeal=%d conservation=%d money=%d score=%d", player.ID, animals, sponsors, player.Appeal, player.Conservation, player.Money, player.Score)
				}
			})
		}
	}
}

func TestStrategyRepairUsesOrdinaryPoisonAction(t *testing.T) {
	s, e := NewConfigured([]string{"甲", "乙"}, 88, matchOptions())
	if e != nil {
		t.Fatal(e)
	}
	s.Phase = "playing"
	s.Pending = nil
	s.Players[0].Money = 0
	s.Players[0].Actions[0].Venom = true
	before, _ := json.Marshal(s)
	a, e := StrategyRepairAdvice(s, 0)
	if e != nil {
		t.Fatal(e)
	}
	after, _ := json.Marshal(s)
	if string(before) != string(after) {
		t.Fatal("repair advice mutated state")
	}
	if len(a.Recommendations) == 0 || a.Recommendations[0].Command.Mode != "x" {
		t.Fatal("repair did not prefer clearing poison")
	}
	n, e := Apply(s, a.Recommendations[0].Command)
	if e != nil {
		t.Fatal(e)
	}
	if !n.VenomRemovedOwn {
		t.Fatal("repair failed to clear venom")
	}
	if _, e = StrategyRepairAdvice(s, 1); e == nil {
		t.Fatal("repair authorized wrong player")
	}
}
