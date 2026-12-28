package game

import (
	"encoding/json"
	"reflect"
	"testing"
)

func markedScene(t *testing.T) *State {
	s := mapped(t, "0")
	s.Ruleset = "marine"
	s.Display = []string{"417", "201", "401", "101", "529", "531"}
	s.DisplayMarks = map[string]int{"417": 0, "529": 1}
	s.Deck = []string{"405", "407", "418", "419", "420", "421"}
	s.Discard = nil
	for i := range s.Players {
		s.Players[i].Hand = nil
		s.Players[i].Money = 20
	}
	return s
}
func TestMarkedDepartureDistinguishesTakingFromDiscard(t *testing.T) {
	for _, actor := range []int{0, 1} {
		s := markedScene(t)
		if err := s.takeDisplay(&s.Players[actor], 0); err != nil {
			t.Fatal(err)
		}
		if s.Players[0].Money != 22 || !contains(s.Players[actor].Hand, "417") || len(s.Discard) != 0 {
			t.Fatal("taking marked card paid wrong owner or duplicated card")
		}
		if _, exists := s.DisplayMarks["417"]; exists {
			t.Fatal("mark survived departure")
		}
	}
	s := markedScene(t)
	if _, err := s.leaveDisplay(4, true); err != nil {
		t.Fatal(err)
	}
	if !contains(s.Players[1].Hand, "529") || s.Players[1].Money != 20 || contains(s.Discard, "529") {
		t.Fatal("discard replacement also paid money or discarded card")
	}
	if s.Display[4] != "" {
		t.Fatal("departure refilled too early")
	}
}
func TestMarkSelectionIgnoresReputationAndRejectsEveryExistingMark(t *testing.T) {
	s := markedScene(t)
	p := &s.Players[0]
	p.Reputation = 0
	if err := s.placeMark(p, Command{Slots: []int{5}}); err != nil {
		t.Fatal("mark wrongly checked reputation", err)
	}
	for _, slot := range []int{0, 1, 3, 4, 5, 9} {
		before, _ := json.Marshal(s)
		if err := s.placeMark(p, Command{Slots: []int{slot}}); err == nil {
			t.Fatal("invalid mark accepted", slot)
		}
		after, _ := json.Marshal(s)
		if string(before) != string(after) {
			t.Fatal("rejected mark mutated state")
		}
	}
	if err := s.placeMark(p, Command{Slots: []int{2}}); err != nil {
		t.Fatal("same owner may mark more than one animal", err)
	}
	v := s.Project(1)
	if v.DisplayMarks["531"] != 0 || v.DisplayMarks["529"] != 1 {
		t.Fatal("public mark owners projected incorrectly")
	}
}
func TestMarksFollowCardsWhenFoldersSlide(t *testing.T) {
	s := markedScene(t)
	if err := s.takeDisplay(&s.Players[0], 1); err != nil {
		t.Fatal(err)
	}
	if err := s.refillChecked(false); err != nil {
		t.Fatal(err)
	}
	if s.Display[3] != "529" || s.DisplayMarks["529"] != 1 {
		t.Fatal("mark stayed attached to original slot")
	}
	if err := s.takeDisplay(&s.Players[0], 3); err != nil {
		t.Fatal(err)
	}
	if s.Players[1].Money != 22 || !contains(s.Players[0].Hand, "529") {
		t.Fatal("shifted mark payout failed")
	}
}
func TestWavesReplaceMarkedDiscardsBeforeNextRefill(t *testing.T) {
	s := markedScene(t)
	s.Display = []string{"417", "401", "201", "101", "405", ""}
	s.DisplayMarks = map[string]int{"417": 0, "401": 1}
	s.Deck = []string{"529", "531", "407"}
	if err := s.refillChecked(false); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(s.Players[0].Hand, []string{"417"}) || !reflect.DeepEqual(s.Players[1].Hand, []string{"401"}) || len(s.Discard) != 0 {
		t.Fatal("wave discarded marked cards rather than replacing", s.Discard)
	}
	if !reflect.DeepEqual(s.Display, []string{"201", "101", "405", "529", "531", "407"}) || len(s.DisplayMarks) != 0 {
		t.Fatal("incorrect wave batches after replacements", s.Display)
	}
	if s.Players[0].Money != 20 || s.Players[1].Money != 20 {
		t.Fatal("discard replacements also paid taking reward")
	}
}
func TestMarkedCardBreakReplacementDoesNotDiscardToHandLimitAgain(t *testing.T) {
	s := markedScene(t)
	s.Exercise = ""
	s.DisplayMarks = map[string]int{"417": 0}
	s.Players[0].Hand = []string{"405", "407", "418"}
	s.Break = s.BreakLimit
	s.Turn = 1
	if err := s.endTurn(); err != nil {
		t.Fatal(err)
	}
	if len(s.Players[0].Hand) != 4 || !contains(s.Players[0].Hand, "417") || len(s.Pending) != 0 {
		t.Fatal("break replacement must occur after hand-limit step")
	}
}

func TestEndTurnWaveReplacementCountsForFollowingBreakHandLimit(t *testing.T) {
	s := markedScene(t)
	s.Exercise = ""
	s.Display = []string{"417", "201", "405", "101", "401", ""}
	s.DisplayMarks = map[string]int{"417": 0}
	s.Deck = []string{"529", "407", "418", "419"}
	s.Players[0].Hand = []string{"450", "451", "452"}
	s.Break = s.BreakLimit
	if err := s.endTurn(); err != nil {
		t.Fatal(err)
	}
	if len(s.Players[0].Hand) != 4 || !contains(s.Players[0].Hand, "417") {
		t.Fatal("end-turn wave did not return marked card")
	}
	if len(s.Pending) == 0 || s.Pending[0].Kind != "discard" || s.Pending[0].Player != 0 || s.Pending[0].Count != 1 {
		t.Fatal("new card escaped subsequent hand-limit step", s.Pending)
	}
}

func TestAnimalSnapTwoOptionalRefillRunsWaveAndMarkBeforeSecondPick(t *testing.T) {
	for _, refill := range []bool{false, true} {
		s := markedScene(t)
		s.Display = []string{"417", "201", "405", "101", "401", "407"}
		s.DisplayMarks = map[string]int{"417": 1}
		s.Deck = []string{"529", "418", "419"}
		s.Resolution = &Resolution{Player: 0, Action: "animals", Phase: "main"}
		if err := s.executeEffect(RuntimeEffect{Op: "snapping_2", Source: "469"}); err != nil {
			t.Fatal(err)
		}
		if err := s.resolveEffectInput(Command{Slots: []int{5}}); err != nil {
			t.Fatal(err)
		}
		if s.Resolution.Input.Kind != "snapRefill" {
			t.Fatal("animal snap2 did not offer optional refill")
		}
		choice := "skip"
		if refill {
			choice = "refill"
		}
		if err := s.resolveEffectInput(Command{Choice: choice}); err != nil {
			t.Fatal(err)
		}
		if s.Resolution.Input.Kind != "snap" || s.Resolution.Input.Count != 1 {
			t.Fatal("missing second pick")
		}
		if refill {
			if s.Display[0] != "201" || !contains(s.Players[1].Hand, "417") {
				t.Fatal("refill must finish waves and mark before second pick")
			}
		} else if s.Display[0] != "417" || s.Display[5] != "" {
			t.Fatal("skipping refill moved display")
		}
	}
}
func TestTakingPathsShareMarkEvents(t *testing.T) {
	for _, mode := range []string{"cardsSnap", "cardsII", "reputation", "takeInRange", "snap", "animalMagnet", "seaMagnet"} {
		t.Run(mode, func(t *testing.T) {
			s := markedScene(t)
			p := &s.Players[0]
			p.Reputation = 13
			s.Resolution = &Resolution{Player: 0, Action: "animals", Phase: "main"}
			var err error
			switch mode {
			case "cardsSnap":
				err = s.cards(p, Command{Mode: "snap", Slots: []int{0}}, 5, false)
			case "cardsII":
				s.Resolution.Action = "cards"
				s.Resolution.Upgraded = true
				err = s.cards(p, Command{}, 1, true)
				if err == nil {
					err = s.resolveEffectInput(Command{Slots: []int{0}})
				}
			case "reputation":
				s.Pending = []Choice{{0, "reputationDraw", 6, "测试"}}
				err = s.choose(Command{Player: 0, Slots: []int{0}})
			case "takeInRange", "snap":
				s.Resolution.Input = &EffectInput{Kind: mode, Count: 1}
				err = s.resolveEffectInput(Command{Slots: []int{0}})
			case "animalMagnet":
				err = s.executeEffect(RuntimeEffect{Op: "animal_magnet"})
			case "seaMagnet":
				s.DisplayMarks["529"] = 0
				err = s.executeEffect(RuntimeEffect{Op: "sea_animal_magnet"})
			}
			if err != nil {
				t.Fatal(err)
			}
			if p.Money != 22 {
				t.Fatalf("%s bypassed mark event: %d", mode, p.Money)
			}
		})
	}
}
func TestMarkedDirectAnimalPlayPaysAfterPrintedCost(t *testing.T) {
	s := markedScene(t)
	p := &s.Players[0]
	p.Money = 12
	p.Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: []Hex{{1, 0}, {1, 1}, {2, 0}, {2, 1}}}}
	s.Resolution = &Resolution{Player: 0, Action: "animals", Power: 2, Upgraded: true, Remaining: 1, Phase: "main"}
	s.Pending = []Choice{{0, "animalNext", 1, "测试"}}
	c := Command{Kind: "choice", Player: 0, Cards: []string{"417"}, Enclosures: []int{1}}
	before, _ := json.Marshal(s)
	if _, err := Apply(s, c); err == nil {
		t.Fatal("mark money incorrectly financed own direct play")
	}
	after, _ := json.Marshal(s)
	if string(before) != string(after) {
		t.Fatal("rejected direct play mutated input")
	}
	p.Money = 13
	n, err := Apply(s, c)
	if err != nil {
		t.Fatal(err)
	}
	if n.Players[0].Money != 2 || n.Display[0] != "" || !contains(n.Players[0].Played, "417") {
		t.Fatal("own mark direct play not paid correctly")
	}
}
func TestDiggingAndMapWaveUseDiscardReplacement(t *testing.T) {
	for _, mode := range []string{"digging", "map_wave"} {
		s := markedScene(t)
		s.Resolution = &Resolution{Player: 0, Action: "build", Phase: "main"}
		var err error
		if mode == "digging" {
			_, err = s.animalChoiceInput(Command{Choice: "display", Slots: []int{0}}, &EffectInput{Kind: "digging", Count: 1})
		} else {
			s.Display[0] = ""
			s.DisplayMarks["401"] = 1
			err = s.executeEffect(RuntimeEffect{Op: "map_wave"})
		}
		if err != nil {
			t.Fatal(err)
		}
		if mode == "digging" && !contains(s.Players[0].Hand, "417") {
			t.Fatal("digging lost marked card")
		}
		if mode == "map_wave" && s.Display[0] != "401" {
			t.Fatal("map wave must remove lowest OCCUPIED folder (201) then refill")
		}
		if len(s.Display) != 6 {
			t.Fatal("immediate refill missing")
		}
	}
}

func TestMapMarkWaitsUntilActionSlideAndAnimalMagnetKeepsGaps(t *testing.T) {
	for _, id := range []string{"12", "13", "T1"} {
		s := mapped(t, id)
		p := &s.Players[0]
		s.Resolution = &Resolution{Player: 0, Action: "build", Phase: "main", Played: 1, Closed: true}
		key := "mark_1"
		if id == "13" {
			key = "marking_1"
		}
		if err := s.queueMapEffects("地图标记", mapFor(p).PlacementBonuses[key].Effects); err != nil {
			t.Fatal(id, err)
		}
		if len(s.Resolution.After) != 1 || len(s.Resolution.Groups) != 0 {
			t.Fatal("map mark executed before action end")
		}
		if err := s.resumeResolution(); err != nil {
			t.Fatal(err)
		}
		if p.Actions[0].Kind != "build" || s.Resolution.Phase != "after" {
			t.Fatal("mark before slide")
		}
	}
	s := markedScene(t)
	s.Players[0].MapID = "12"
	s.Resolution = &Resolution{Player: 0, Action: "association", Phase: "main"}
	d := mapFor(&s.Players[0])
	es, err := s.mapEffects("动物吸引", d.ProjectBonuses[3].Immediate, "")
	if err != nil {
		t.Fatal(err)
	}
	if err = s.executeEffect(es[0]); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(s.Display, []string{"", "201", "", "101", "", ""}) || len(s.Players[0].Hand) != 4 {
		t.Fatal("magnet refilled while taking all animals")
	}
}
