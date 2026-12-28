package game

import (
	"encoding/json"
	"math"
	"os"
	"reflect"
	"sort"
	"testing"
	"time"
)

func TestStrategyPlanVisibleInformationAndPurity(t *testing.T) {
	testStrategyVisibleInformationAndPurity(t, StrategyPlannedAdvice, EvaluatePlannedStrategyCommand)
}

func TestStrategyPlanBuildsForNextAnimal(t *testing.T) {
	s, e := NewConfigured([]string{"甲", "乙"}, 88, matchOptions())
	if e != nil {
		t.Fatal(e)
	}
	s.Phase = "playing"
	s.Pending = nil
	s.Players[0].Hand = []string{"471"}
	s.Players[0].Money = 30
	s.Players[0].Discount = 8
	s.Players[0].Actions = []ActionCard{{Kind: "cards"}, {Kind: "sponsors"}, {Kind: "association"}, {Kind: "animals"}, {Kind: "build"}}
	s.Players[0].Enclosures = []Enclosure{{ID: 1, Kind: "pavilion", Cells: []Hex{{Q: 0, R: 4}}}}
	// Map bonuses are already covered, isolating construction -> admission
	// from the now-conservative unknown-card information boundary.
	for _, cell := range boardFor(&s.Players[0]) {
		if cell.Bonus != "" && cell.Hex != (Hex{Q: 0, R: 4}) {
			s.Players[0].Enclosures = append(s.Players[0].Enclosures, Enclosure{ID: len(s.Players[0].Enclosures) + 1, Kind: "enclosure", Cells: []Hex{cell.Hex}})
		}
	}
	s.Players[0].Objectives = nil
	s.Display = []string{"101", "102", "103", "104", "105", "106"}
	s.Projects = nil
	a, e := StrategyPlannedAdvice(s, 0, 12)
	if e != nil {
		t.Fatal(e)
	}
	b, e := StrategyBaselineAdvice(s, 0, 12)
	if e != nil {
		t.Fatal(e)
	}
	t.Logf("planner=%+v baseline=%+v", a.Recommendations[0], b.Recommendations[0])
	if a.Recommendations[0].Command.Action != "build" || a.Recommendations[0].Command.Buildings[0].Kind != "enclosure" {
		t.Fatal("planner failed to invest in enclosure for visible animal")
	}
	if b.Recommendations[0].Command.Action == "build" {
		t.Fatal("fixture must distinguish delayed planning from baseline")
	}
	r, e := EvaluatePlannedStrategyCommand(s, 0, a.Recommendations[0].Command)
	if e != nil {
		t.Fatal(e)
	}
	if !reflect.DeepEqual(r, a.Recommendations[0]) {
		t.Fatal("actual action and recommendation used different scoring")
	}
}

func TestStrategyPlanUnknownDrawDoesNotChangeGenericBuildCandidates(t *testing.T) {
	s, e := NewConfigured([]string{"甲", "乙"}, 88, matchOptions())
	if e != nil {
		t.Fatal(e)
	}
	s.Phase = "playing"
	s.Pending = nil
	s.Display = nil
	s.Players[0].Hand = []string{"471"}
	s.Players[0].Money = 40
	m, v, e := strategyModel(s, 0)
	if e != nil {
		t.Fatal(e)
	}
	known := strategyKnown(m, v, 0)
	delete(known, "471") // Represents a hypothetical unknown future draw.
	constructionSet := func(state *State) []string {
		t.Helper()
		pl := strategyPlanner{who: 0, known: known, remaining: 500}
		buildings := []string{}
		for _, node := range pl.expand(state) {
			if len(node.s.Players[0].Enclosures) > len(state.Players[0].Enclosures) {
				last := node.s.Players[0].Enclosures[len(node.s.Players[0].Enclosures)-1]
				data, err := json.Marshal(last)
				if err != nil {
					t.Fatal(err)
				}
				buildings = append(buildings, string(data))
			}
			for _, id := range state.Players[0].Hand {
				if contains(node.s.Players[0].Played, id) {
					t.Fatal("planner played hypothetical unknown card")
				}
			}
		}
		sort.Strings(buildings)
		return buildings
	}
	empty := Clone(m)
	empty.Players[0].Hand = nil
	expected := constructionSet(empty)
	if len(expected) == 0 {
		t.Fatal("empty known hand must still permit generic coverage buildings")
	}
	// Animals of different sizes and a sponsor must all produce the same
	// generic construction options as an empty known hand. Unknown count
	// value is allowed; invented identity/size information is not.
	for _, id := range []string{"471", "401", "201"} {
		unknown := Clone(m)
		unknown.Players[0].Hand = []string{id}
		delete(known, id)
		if got := constructionSet(unknown); !reflect.DeepEqual(got, expected) {
			t.Fatalf("unseen card%s changed generic construction options", id)
		}
	}
}

func TestStrategyPlanActualCommandsShareScoringAndDoNotChangeAdvice(t *testing.T) {
	s, e := NewConfigured([]string{"甲", "乙"}, 88, matchOptions())
	if e != nil {
		t.Fatal(e)
	}
	s.Phase = "playing"
	s.Pending = nil
	a, e := StrategyPlannedAdvice(s, 0, 12)
	if e != nil {
		t.Fatal(e)
	}
	if len(a.Recommendations) > strategyPlanRoots {
		t.Fatal("unplanned candidates entered planned ranking")
	}
	for _, expected := range a.Recommendations {
		c := expected.Command
		c.ConfirmTurn = false // The ordinary UI omits this field.
		actual, e := EvaluatePlannedStrategyCommand(s, 0, c)
		if e != nil {
			t.Fatal(e)
		}
		if actual.Score != expected.Score || actual.Label != expected.Label || !reflect.DeepEqual(actual.Reasons, expected.Reasons) {
			t.Fatalf("confirmation pause changed scoring: expected=%+v actual=%+v", expected, actual)
		}
	}
	// Evaluate an arbitrary legal intent outside the shortlist as well.
	m, _, _ := strategyModel(s, 0)
	for _, c := range strategyCandidates(m, 0) {
		if _, e = Apply(s, c); e == nil {
			if _, e = EvaluatePlannedStrategyCommand(s, 0, c); e != nil {
				t.Fatal(e)
			}
			break
		}
	}
	b, e := StrategyPlannedAdvice(s, 0, 12)
	if e != nil {
		t.Fatal(e)
	}
	if !reflect.DeepEqual(a, b) {
		t.Fatal("evaluating an actual intent changed recommendation roots")
	}
}

func TestStrategyPlanDoesNotClassifyUnknownSearchOrMagnetCards(t *testing.T) {
	for _, op := range []string{"project_search", "animal_magnet"} {
		var expected float64
		for i, id := range []string{"401", "201"} {
			s, e := NewConfigured([]string{"甲", "乙"}, 88, matchOptions())
			if e != nil {
				t.Fatal(e)
			}
			s.Phase = "playing"
			s.Players[0].Hand = nil
			s.Players[0].Objectives = nil
			s.Display = nil
			s.Pending = []Choice{{Player: 0, Kind: "effect", Count: 1}}
			s.Resolution = &Resolution{Player: 0, Action: "animals", Phase: "main", Groups: [][]RuntimeEffect{{{ID: "uncertain", Source: "101", Op: op, Tag: "predator"}}}}
			s.Deck = []string{id, id, id}
			if op == "animal_magnet" {
				s.Display = []string{id}
			}
			pl := strategyPlanner{who: 0, known: map[string]bool{}, remaining: 100}
			c := Command{Kind: "choice", Player: 0, Choice: "uncertain", ConfirmTurn: true}
			if !pl.uncertainCommand(s, c) {
				t.Fatal("unknown category effect missed information boundary")
			}
			nodes := pl.expand(s)
			if len(nodes) == 0 {
				t.Fatal("no legal boundary estimate")
			}
			if !nodes[0].boundary || len(nodes[0].s.Players[0].Hand) != 0 {
				t.Fatal("unknown stand-in category created fictitious hand gain")
			}
			if i == 0 {
				expected = nodes[0].score
			} else if expected != nodes[0].score {
				t.Fatalf("%s estimate depended on stand-in kind", op)
			}
		}
	}
}

func TestStrategyPlanRefreshesEmptyHandInsteadOfHoardingResources(t *testing.T) {
	s, e := NewConfigured([]string{"甲", "乙"}, 88, matchOptions())
	if e != nil {
		t.Fatal(e)
	}
	s.Phase = "playing"
	s.Pending = nil
	p := &s.Players[0]
	p.Hand = nil
	p.Objectives = nil
	p.Money = 1000
	p.X = 6
	p.Available = 0
	p.Actions = []ActionCard{{Kind: "animals"}, {Kind: "build"}, {Kind: "association"}, {Kind: "sponsors"}, {Kind: "cards"}}
	p.Enclosures = nil
	for _, cell := range boardFor(p) {
		p.Enclosures = append(p.Enclosures, Enclosure{ID: len(p.Enclosures) + 1, Kind: "enclosure", Cells: []Hex{cell.Hex}})
	}
	a, e := StrategyPlannedAdvice(s, 0, 3)
	if e != nil {
		t.Fatal(e)
	}
	c := a.Recommendations[0].Command
	if c.Action != "cards" || c.Mode == "x" {
		t.Fatalf("wealthy empty-hand zoo did not refresh cards: %+v", a.Recommendations[0])
	}
	m, v, _ := strategyModel(s, 0)
	pl := strategyPlanner{who: 0, known: strategyKnown(m, v, 0)}
	more := Clone(m)
	more.Players[0].Money += 1000
	more.Players[0].X += 20
	if math.Abs(pl.value(more)-pl.value(m)) > 1e-9 {
		t.Fatalf("unused excess money or X still grows heuristic score: %.16f vs %.16f", pl.value(more), pl.value(m))
	}
}

// Explicit opt-in because paired, complete matches are strength experiments,
// not a cheap unit suite. The seeds and seat swaps are reproducible.
func TestStrategyPairedStrength(t *testing.T) {
	if os.Getenv("ARKNOVA_STRATEGY_BENCH") == "" {
		t.Skip("set ARKNOVA_STRATEGY_BENCH=1 to run paired strength experiment")
	}
	seeds := []uint64{182, 391}
	if os.Getenv("ARKNOVA_STRATEGY_BENCH") == "heldout" {
		seeds = []uint64{907, 1201}
	}
	for _, rules := range []string{"base", "marine"} {
		if os.Getenv("ARKNOVA_STRATEGY_BENCH") == "diagnose" && rules == "marine" {
			break
		}
		if contains([]string{"smoke", "diagnose"}, os.Getenv("ARKNOVA_STRATEGY_BENCH")) {
			if rules == "base" {
				seeds = []uint64{182}
			} else {
				seeds = []uint64{391}
			}
		}
		wins, draws, total, diff, turns := 0, 0, 0, 0, 0
		latencies := []time.Duration{}
		for _, seed := range seeds {
			for seat := 0; seat < 2; seat++ {
				if contains([]string{"smoke", "diagnose"}, os.Getenv("ARKNOVA_STRATEGY_BENCH")) && seat > 0 {
					break
				}
				o := matchOptions()
				o.Ruleset = rules
				o.Peaceful = false
				if rules == "marine" {
					o.ActionCards = "draft"
				}
				s, e := NewConfigured([]string{"甲", "乙"}, seed, o)
				if e != nil {
					t.Fatal(e)
				}
				var turnStart *State
				repairs := 0
				for step := 0; s.Phase != "ended" && step < 2400; step++ {
					if s.Phase == "playing" && len(s.Pending) == 0 && s.Resolution == nil && !s.AwaitingConfirmation && !s.InBreak {
						turnStart = Clone(s)
					}
					who := DecisionPlayer(s)
					started := time.Now()
					var a Advice
					if who == seat {
						a, e = StrategyPlannedAdvice(s, who, 12)
						latencies = append(latencies, time.Since(started))
					} else {
						a, e = StrategyBaselineAdvice(s, who, 12)
					}
					if e != nil {
						t.Fatalf("%s seed=%d seat=%d step=%d: %v", rules, seed, seat, step, e)
					}
					if os.Getenv("ARKNOVA_STRATEGY_BENCH") == "diagnose" && step >= 499 && who == seat && s.Phase == "playing" && len(s.Pending) == 0 && s.Resolution == nil {
						b, _ := json.MarshalIndent(s, "", "  ")
						if e := os.WriteFile("../../strategy-stalled-state.json", b, 0644); e != nil {
							t.Fatal(e)
						}
						t.Logf("stalled player=%+v", s.Players[seat])
						for _, r := range a.Recommendations {
							t.Logf("ranking %s score=%v reasons=%v", r.Label, r.Score, r.Reasons)
						}
						m, _, _ := strategyModel(s, who)
						for _, c := range strategyCandidates(m, who) {
							if c.Action == "cards" {
								r, e := EvaluatePlannedStrategyCommand(s, who, c)
								if e == nil {
									t.Logf("refresh alternative %s score=%v reasons=%v", r.Label, r.Score, r.Reasons)
								}
							}
						}
						t.Fatal("saved stalled state for diagnosis")
					}
					if a.NeedsUndo {
						if turnStart == nil || repairs > 12 {
							t.Fatal("repair loop")
						}
						repairs++
						s = Clone(turnStart)
						a, e = StrategyRepairAdvice(s, who)
						if e != nil {
							t.Fatal(e)
						}
					}
					var n *State
					for _, r := range a.Recommendations {
						n, e = Apply(s, r.Command)
						if e == nil {
							break
						}
					}
					if n == nil || e != nil {
						t.Fatalf("all candidates rejected: %v", e)
					}
					s = n
					if step%250 == 249 {
						t.Logf("progress %s seed=%d seat=%d step=%d turn=%d planner appeal=%d cp=%d money=%d x=%d baseline appeal=%d cp=%d", rules, seed, seat, step, s.Turn, s.Players[seat].Appeal, s.Players[seat].Conservation, s.Players[seat].Money, s.Players[seat].X, s.Players[1-seat].Appeal, s.Players[1-seat].Conservation)
					}
				}
				if s.Phase != "ended" {
					t.Fatalf("%s seed=%d seat=%d did not finish turn=%d", rules, seed, seat, s.Turn)
				}
				delta := s.Players[seat].Score - s.Players[1-seat].Score
				if delta > 0 {
					wins++
				}
				if delta == 0 {
					draws++
				}
				total++
				diff += delta
				turns += s.Turn
				t.Logf("%s seed=%d plannerSeat=%d score=%d baseline=%d delta=%+d turns=%d repairs=%d", rules, seed, seat, s.Players[seat].Score, s.Players[1-seat].Score, delta, s.Turn, repairs)
			}
		}
		sort.Slice(latencies, func(i, j int) bool { return latencies[i] < latencies[j] })
		sum := time.Duration(0)
		for _, d := range latencies {
			sum += d
		}
		t.Logf("RESULT %s wins=%d/%d draws=%d meanDelta=%.2f meanTurns=%.1f meanLatency=%s p95=%s max=%s decisions=%d", rules, wins, total, draws, float64(diff)/float64(total), float64(turns)/float64(total), sum/time.Duration(len(latencies)), latencies[len(latencies)*95/100], latencies[len(latencies)-1], len(latencies))
	}
}
