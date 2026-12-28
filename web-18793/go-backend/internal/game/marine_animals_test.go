package game

import (
	"reflect"
	"strings"
	"testing"
)

func marineAnimalsScene(t *testing.T, variant, power int, up bool, ids ...string) *State {
	s := sponsorScene(t, ids...)
	setAction(&s.Players[0], "animals", power, up)
	s.Players[0].Actions[power-1].Variant = variant
	for _, id := range ids {
		d, err := s.definition(id)
		if err != nil {
			t.Fatal(err)
		}
		if d.Kind == "animal" {
			if err := seedAnimalEnclosure(&s.Players[0], d.Animal); err != nil {
				t.Fatal(err)
			}
		}
	}
	return s
}

func TestMarineAnimalsOneWaiverCommitsOneAnimalAndLocksFace(t *testing.T) {
	for _, up := range []bool{false, true} {
		power := 5
		if up {
			power = 3
		}
		s := marineAnimalsScene(t, 1, power, up, "420", "419")
		s.Deck = []string{"201"}
		s = applyOK(t, s, Command{Kind: "action", Action: "animals"})
		rejectUnchanged(t, s, Command{Kind: "choice", Cards: []string{"420"}, Enclosures: []int{1}})
		s = applyOK(t, s, Command{Kind: "choice", AnimalWaiver: true, IgnoreRequirement: "europe", Cards: []string{"420"}, Enclosures: []int{1}})
		if !s.Resolution.AnimalWaiver || s.Resolution.Remaining != 0 {
			t.Fatal("waiver did not commit one-animal mode")
		}
		s = restoreAssociationState(t, s)
		rejectUnchanged(t, s, Command{Kind: "choice", Cards: []string{"419"}, Enclosures: []int{2}})
		s = chooseEffect(t, s, "hunter")
		s = resolveGains(t, s)
		if s.Turn != 1 || s.Players[0].Money != 16 || !reflect.DeepEqual(s.Players[0].Hand, []string{"419"}) {
			t.Fatal("waiver changed price or allowed a second animal")
		}
	}
	s := marineAnimalsScene(t, 1, 4, false, "420")
	s = applyOK(t, s, Command{Kind: "action", Action: "animals"})
	rejectUnchanged(t, s, Command{Kind: "choice", AnimalWaiver: true, IgnoreRequirement: "europe", Cards: []string{"420"}, Enclosures: []int{1}})
	s.Players[0].Actions[3].Upgraded = true
	rejectUnchanged(t, s, Command{Kind: "choice", AnimalWaiver: true, IgnoreRequirement: "europe", Cards: []string{"420"}, Enclosures: []int{1}})
}

func TestMarineAnimalsOneDoesNotWaiveWholeRepeatedRequirementOrSource(t *testing.T) {
	s := marineAnimalsScene(t, 1, 5, false, "402")
	s.Players[0].Played = []string{"405"}
	s = applyOK(t, s, Command{Kind: "action", Action: "animals"})
	c := Command{Kind: "choice", AnimalWaiver: true, IgnoreRequirement: "predator", Cards: []string{"402"}, Enclosures: []int{1}}
	rejectUnchanged(t, s, c)
	s.Players[0].Played = []string{"401"}
	s = applyOK(t, s, c)
	if s.Resolution.Remaining != 0 || s.Players[0].Money != 4 {
		t.Fatal("one icon waiver")
	}
	s = marineAnimalsScene(t, 1, 5, false, "420")
	s.Players[0].Hand = nil
	s.Display = []string{"420"}
	s = applyOK(t, s, Command{Kind: "action", Action: "animals"})
	rejectUnchanged(t, s, Command{Kind: "choice", AnimalWaiver: true, IgnoreRequirement: "europe", Cards: []string{"420"}, Enclosures: []int{1}})
}

func TestMarineAnimalsTwoProofIsPublicButObjectivesStayPrivate(t *testing.T) {
	for _, up := range []bool{false, true} {
		s := marineAnimalsScene(t, 2, 2, up, "486", "201")
		s.Deck = []string{"417", "223", "405", "550", "419", "247", "208"}
		s = applyOK(t, s, Command{Kind: "action", Action: "animals", Cards: []string{"486"}, Enclosures: []int{1}})
		s = resolveGains(t, s)
		if s.Players[0].Actions[0].Kind != "animals" || s.Resolution.Phase != "after" {
			t.Fatal("hunter before slide")
		}
		s = chooseEffect(t, s, "marine_hunter")
		if len(s.Project(1).Resolution.ProofHand) != 0 {
			t.Fatal("proof exposed before opt-in")
		}
		s = applyOK(t, s, Command{Kind: "choice", Choice: "reveal"})
		s = restoreAssociationState(t, s)
		v := s.Project(1)
		count := 4
		if up {
			count = 6
		}
		if !reflect.DeepEqual(v.Resolution.ProofHand, []string{"201"}) || len(v.Revealed) != count || len(v.Players[0].Hand) != 0 || len(v.Players[0].Objectives) != 0 {
			t.Fatal("proof/public hunter/privacy mismatch")
		}
		rejectUnchanged(t, s, Command{Kind: "choice", Cards: []string{"223"}})
		s = applyOK(t, s, Command{Kind: "choice", Cards: []string{"417"}})
		if s.Turn != 1 || s.Break != 0 || len(s.Discard) != count-1 || !reflect.DeepEqual(s.Players[0].Hand, []string{"201", "417"}) {
			t.Fatal("hunter result or wave incorrectly triggered")
		}
	}
}

func TestMarineAnimalsTwoImmediateHunterPreventsAfterHunter(t *testing.T) {
	s := marineAnimalsScene(t, 2, 2, false, "420")
	s.Players[0].Partners = []string{"europe"}
	s.Deck = []string{"417", "223", "405", "550", "201"}
	s = applyOK(t, s, Command{Kind: "action", Action: "animals", Cards: []string{"420"}, Enclosures: []int{1}})
	for _, e := range s.Resolution.Groups[0] {
		if e.Op == "marine_hunter" {
			t.Fatal("action hunter mixed into immediate group")
		}
	}
	s = chooseEffect(t, s, "hunter")
	s = applyOK(t, s, Command{Kind: "choice", Cards: []string{"417"}})
	s = resolveGains(t, s)
	s = chooseEffect(t, s, "marine_hunter")
	if s.Turn != 1 || len(s.Deck) != 4 || !reflect.DeepEqual(s.Players[0].Hand, []string{"417"}) {
		t.Fatal("second hunter ignored instant draw")
	}
	s = marineAnimalsScene(t, 2, 2, false, "486")
	s.Players[0].Multipliers = map[string]int{"animals": 1}
	s = applyOK(t, s, Command{Kind: "action", Action: "animals"})
	if s.Pending[0].Kind != "animalNext" {
		t.Fatal("multiplier must not block marine animals")
	}
	s = marineAnimalsScene(t, 2, 2, false, "486")
	s.Players[0].Multipliers = map[string]int{"animals": 1}
	// Taking X is not an execution of the printed hunter text.
	s = applyOK(t, s, Command{Kind: "action", Action: "animals", Mode: "x"})
	if s.Resolution == nil || len(s.Resolution.After) != 0 {
		t.Fatal("taking X queued hunter")
	}
}

func TestMarineAnimalsTwoEmptyHandNoHitsAndDecline(t *testing.T) {
	for _, skip := range []bool{false, true} {
		s := marineAnimalsScene(t, 2, 2, true, "486")
		s.Deck = []string{"201", "223", "247", "208", "209", "205"}
		s = applyOK(t, s, Command{Kind: "action", Action: "animals", Cards: []string{"486"}, Enclosures: []int{1}})
		s = resolveGains(t, s)
		s = chooseEffect(t, s, "marine_hunter")
		choice := "reveal"
		if skip {
			choice = "skip"
		}
		s = applyOK(t, s, Command{Kind: "choice", Choice: choice})
		if s.Turn != 1 || len(s.Players[0].Hand) != 0 {
			t.Fatal("empty hand hunt completion")
		}
		want := 6
		if skip {
			want = 0
		}
		if len(s.Discard) != want || len(s.Deck) != 6-want {
			t.Fatal("nonanimal hunter selected sponsor or skipped incorrectly")
		}
	}
}

func TestMarineAnimalsFourPaysBeforeMarkerRewardsAndUsesCurrentRange(t *testing.T) {
	s := marineAnimalsScene(t, 4, 3, true, "486", "419")
	s.Players[0].Hand = nil
	s.Players[0].Reputation = 3
	s.Display = []string{"201", "486", "419", "223", "247", "405"}
	s.DisplayMarks = map[string]int{"486": 0}
	s = applyOK(t, s, Command{Kind: "action", Action: "animals"})
	c := Command{Kind: "choice", Cards: []string{"486"}, Enclosures: []int{1}}
	s.Players[0].Money = 4
	rejectUnchanged(t, s, c)
	s.Players[0].Money = 20
	rejectUnchanged(t, s, Command{Kind: "choice", Cards: []string{"419"}, Enclosures: []int{2}})
	s = applyOK(t, s, c)
	if s.Players[0].Money != 16 || s.Players[0].Reputation != 3 {
		t.Fatal("marker reward timing")
	}
	s = resolveGains(t, restoreAssociationState(t, s))
	if s.Players[0].Reputation != 4 || s.Display[1] != "" || s.Display[2] != "419" {
		t.Fatal("marked reputation or premature refill")
	}
	s = applyOK(t, s, Command{Kind: "choice", Cards: []string{"419"}, Enclosures: []int{2}})
	s = resolveGains(t, s)
	s = chooseEffect(t, s, "mark")
	s = applyOK(t, s, Command{Kind: "choice", Slots: []int{5}})
	s = chooseEffect(t, s, "boost_animal")
	s = applyOK(t, s, Command{Kind: "choice", Choice: "skip"})
	if s.Turn != 1 || s.Players[0].Money != 8 || s.Players[0].Appeal != 5 || s.Players[0].Reputation != 4 || s.DisplayMarks["405"] != 0 {
		t.Fatal("marked chain result")
	}
}

func TestMarineAnimalsFourOnlyOwnDisplayPlayGivesReputation(t *testing.T) {
	for _, mode := range []string{"opponent", "hand", "ordinaryI"} {
		up := mode != "ordinaryI"
		s := marineAnimalsScene(t, 4, 2, up, "486")
		if mode == "opponent" {
			s.Players[0].Hand = nil
			s.Display = []string{"486"}
			s.DisplayMarks = map[string]int{"486": 1}
		}
		if mode == "hand" {
			s.DisplayMarks = map[string]int{"486": 0}
			if err := s.displayDeparture("486", false); err != nil {
				t.Fatal(err)
			}
		}
		s = applyOK(t, s, Command{Kind: "action", Action: "animals", Cards: []string{"486"}, Enclosures: []int{1}})
		s = resolveGains(t, s)
		if s.Players[0].Reputation != 0 || s.Players[1].Reputation != InitialReputation {
			t.Fatal("overbroad marked reputation predicate", mode)
		}
	}
}

func TestMarineAnimalsFourMultiplierDefersMarksUntilBothExecutions(t *testing.T) {
	s := marineAnimalsScene(t, 4, 2, false, "486", "405")
	s.Players[0].Multipliers = map[string]int{"animals": 1}
	s.Display = []string{"201", "417", "419", "223", "247", "550"}
	s = applyOK(t, s, Command{Kind: "action", Action: "animals", Cards: []string{"486"}, Enclosures: []int{1}})
	s = resolveGains(t, s)
	if s.Resolution.Input == nil || s.Resolution.Input.Kind != "repeatAction" || len(s.DisplayMarks) > 0 {
		t.Fatal("marked between executions")
	}
	s = applyOK(t, s, Command{Kind: "choice"})
	s = applyOK(t, s, Command{Kind: "choice", Cards: []string{"405"}, Enclosures: []int{2}})
	s = resolveGains(t, s)
	if s.Players[0].Actions[0].Kind != "animals" {
		t.Fatal("missing aggregate slide")
	}
	s = chooseEffect(t, s, "mark")
	s = applyOK(t, s, Command{Kind: "choice", Slots: []int{1}})
	s = restoreAssociationState(t, s)
	s = chooseEffect(t, s, "mark")
	rejectUnchanged(t, s, Command{Kind: "choice", Slots: []int{1}})
	s = applyOK(t, s, Command{Kind: "choice", Slots: []int{2}})
	s = chooseEffect(t, s, "clever")
	s = applyOK(t, s, Command{Kind: "choice", Choice: "skip"})
	if s.Turn != 1 || len(s.DisplayMarks) != 2 {
		t.Fatal("multiplier marks count")
	}
	for _, m := range s.Messages {
		if strings.Contains(m, "公开当前") {
			t.Fatal("unrelated hand reveal")
		}
	}
}
