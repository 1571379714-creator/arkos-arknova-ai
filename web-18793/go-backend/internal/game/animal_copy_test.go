package game

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"
)

func TestCamouflageOptionalSingleAnimalAndWholeTurnExpiry(t *testing.T) {
	s := sponsorScene(t, "558")
	p := &s.Players[0]
	p.Money = 20
	d, _ := s.definition("558")
	if err := seedAnimalEnclosure(p, d.Animal); err != nil {
		t.Fatal(err)
	}
	setAction(p, "animals", 2, false)
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "animals"})
	// The ticket represents an earlier source in the same turn, including a
	// completed nested Animals action. It is not consumed merely by moving cards.
	if err := s.executeEffect(RuntimeEffect{Source: "548", Op: "camouflage"}); err != nil {
		t.Fatal(err)
	}
	if err := moveAction(&s.Players[0], "build", 1); err != nil {
		t.Fatal(err)
	}
	before, _ := json.Marshal(s)
	for _, c := range []Command{
		{Kind: "choice", Player: 0, Cards: []string{"558"}, Enclosures: []int{1}},
		{Kind: "choice", Player: 0, Cards: []string{"558"}, Enclosures: []int{1}, Camouflage: "549", IgnoreRequirement: "university"},
		{Kind: "choice", Player: 0, Cards: []string{"558"}, Enclosures: []int{1}, Camouflage: "548", IgnoreRequirement: "water"},
	} {
		if _, err := Apply(s, c); err == nil {
			t.Fatal("invalid waiver accepted", c)
		}
	}
	after, _ := json.Marshal(s)
	if string(before) != string(after) {
		t.Fatal("failed waiver consumed ticket")
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Cards: []string{"558"}, Enclosures: []int{1}, Camouflage: "548", IgnoreRequirement: "university"})
	if len(s.Players[0].Camouflages) != 0 || s.Players[0].Money != 4 || !contains(s.Players[0].Played, "558") {
		t.Fatal("waiver or normal payment")
	}
	// A new unused ticket survives pending effects, then expires at root turn end.
	if err := s.executeEffect(RuntimeEffect{Source: "549", Op: "camouflage"}); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 8 && s.Phase != "exerciseComplete"; i++ {
		if s.Pending[0].Kind != "effect" {
			t.Fatal("unexpected", s.Pending)
		}
		s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: s.Resolution.Groups[0][0].ID})
	}
	if s.Phase != "exerciseComplete" || len(s.Players[0].Camouflages) > 0 {
		t.Fatal("unused camouflage leaked to next turn")
	}
}
func TestCamouflageCannotWaiveCostOrTwoCopiesOfRequirement(t *testing.T) {
	s := sponsorScene(t, "558")
	p := &s.Players[0]
	p.Money = 0
	p.Camouflages = []string{"548"}
	setAction(p, "animals", 2, false)
	d, _ := s.definition("558")
	_ = seedAnimalEnclosure(p, d.Animal)
	if _, err := Apply(s, Command{Kind: "action", Player: 0, Action: "animals", Cards: []string{"558"}, Enclosures: []int{1}, Camouflage: "548", IgnoreRequirement: "university"}); err == nil || !strings.Contains(err.Error(), "钱币") {
		t.Fatal("waived cost", err)
	}
	a := AnimalFacts{Requirements: []string{"science", "science"}}
	a.Requirements = remove(append([]string{}, a.Requirements...), "science")
	if err := s.animalConditions(p, a); err == nil {
		t.Fatal("one waiver removed whole repeated requirement")
	}
	if len(p.Camouflages) != 1 {
		t.Fatal("failed admission spent ticket")
	}
}
func TestSymbiosisOnlyOtherUnrescuedSeaOrdinaryAbility(t *testing.T) {
	s := searchScene(t)
	p := &s.Players[0]
	p.Played = []string{"535", "552", "536", "558", "550"}
	p.Rescued = []string{"550"}
	s.Deck = []string{"201", "417", "223", "405"}
	s.Discard = nil
	if err := s.executeEffect(RuntimeEffect{Source: "535", Op: "symbiosis"}); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(s.Resolution.Input.Cards, []string{"552:0"}) {
		t.Fatal("symbiosis offered self, reef, nonsea or rescued", s.Resolution.Input)
	}
	if _, err := Apply(s, Command{Kind: "choice", Player: 0, Choice: "536:0"}); err == nil {
		t.Fatal("reef copied")
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "552:0"})
	// Three sea icons (including rescued 550) plus 552's reptile = 4.
	if s.Resolution.Input.Kind != "scubaDive" || !reflect.DeepEqual(s.Revealed, []string{"201", "417", "223", "405"}) {
		t.Fatal("copied one ordinary ability did not run with actor icons", s.Revealed)
	}
	if s.Players[0].Appeal != 0 || len(s.Resolution.After) != 0 {
		t.Fatal("copied printed score or triggered all reefs")
	}
}
func TestSymbiosisCopiedPouchKeepsExecutionHostAndRelease(t *testing.T) {
	for _, throughCopy := range []bool{false, true} {
		s := searchScene(t)
		p := &s.Players[0]
		p.Played = []string{"535", "547", "548"}
		p.Hand = []string{"401", "201"}
		_ = s.executeEffect(RuntimeEffect{Source: "535", Op: "symbiosis"})
		if throughCopy {
			s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "547:0"})
			if contains(s.Resolution.Input.Cards, "547:0") || contains(s.Resolution.Input.Cards, "535:0") {
				t.Fatal("recursive chain offered a used symbiosis")
			}
			before, _ := json.Marshal(s)
			if _, err := Apply(s, Command{Kind: "choice", Player: 0, Choice: "547:0"}); err == nil {
				t.Fatal("repeated copied symbiosis accepted")
			}
			after, _ := json.Marshal(s)
			if string(before) != string(after) {
				t.Fatal("invalid copy mutated state")
			}
			var restored State
			if err := json.Unmarshal(before, &restored); err != nil {
				t.Fatal(err)
			}
			s = &restored
			if !reflect.DeepEqual(s.Resolution.Input.CopyTrail, []string{"535", "547"}) {
				t.Fatal("reload lost copy trail")
			}
		}
		s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "548:1"})
		if s.Resolution.Input.Kind != "animalPouch" || s.Resolution.Input.Source != "535" {
			t.Fatal("wrong copied pouch host")
		}
		replay := Clone(s)
		command := Command{Kind: "choice", Player: 0, Cards: []string{"401"}}
		s = applyOK(t, s, command)
		replay = applyOK(t, replay, command)
		a, _ := json.Marshal(s)
		b, _ := json.Marshal(replay)
		if string(a) != string(b) {
			t.Fatal("copied pouch replay diverged")
		}
		p = &s.Players[0]
		if !reflect.DeepEqual(p.Tucked["535"], []string{"401"}) || len(p.Tucked["548"]) != 0 || p.Appeal != 2 {
			t.Fatal("copied pouch reward or host wrong", p.Tucked, p.Appeal)
		}
		if len(s.Project(1).Players[0].Tucked) > 0 {
			t.Fatal("opponent saw tucked identity")
		}
		if err := s.releaseAnimal(p, "548", 0); err != nil {
			t.Fatal(err)
		}
		if contains(s.Discard, "401") {
			t.Fatal("target release discarded copier pouch")
		}
		if err := s.releaseAnimal(p, "535", 0); err != nil {
			t.Fatal(err)
		}
		if !contains(s.Discard, "401") || len(p.Tucked["535"]) > 0 {
			t.Fatal("copier release lost pouch")
		}
	}
}

func TestSymbiosisOnlyOtherCopyTerminatesWithoutRecursion(t *testing.T) {
	s := searchScene(t)
	s.Players[0].Played = []string{"535", "547"}
	_ = s.executeEffect(RuntimeEffect{Source: "535", Op: "symbiosis"})
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "547:0"})
	if s.Resolution != nil && s.Resolution.Input != nil {
		t.Fatal("cycle did not terminate")
	}
	if s.Players[0].Appeal != 0 {
		t.Fatal("copy generated unprinted points")
	}
}
