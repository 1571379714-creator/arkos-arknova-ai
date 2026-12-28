package game

import (
	"encoding/json"
	"reflect"
	"testing"
)

func bonusScene(t *testing.T, set string) *State {
	s := sponsorScene(t)
	s.Ruleset = set
	s.BonusTiles = map[string][]string{"5": {"money_10", "draw_cards_3"}, "8": {"reputation_2", "marketing"}}
	s.Resolution = &Resolution{Player: 0, Action: "sponsors", Phase: "after", Closed: true}
	s.Players[0].Conservation = 4
	return s
}
func TestTrackBonusSetupPhysicalPoolForEveryPlayerCount(t *testing.T) {
	for _, set := range []string{"base", "marine"} {
		for n := 1; n <= 4; n++ {
			names := make([]string, n)
			s, err := NewRuleset(names, 123, set)
			if err != nil {
				t.Fatal(err)
			}
			seen := map[string]bool{}
			for _, tiles := range s.BonusTiles {
				for _, id := range tiles {
					if seen[id] {
						t.Fatal("duplicate physical tile")
					}
					seen[id] = true
				}
			}
			want := 4
			if set == "marine" {
				want = 5
			}
			if len(seen) != want || len(s.BonusTiles["5"]) != 2 || len(s.BonusTiles["8"]) != 2 {
				t.Fatal(set, n, s.BonusTiles)
			}
			again, _ := NewRuleset(names, 123, set)
			if !reflect.DeepEqual(s.BonusTiles, again.BonusTiles) {
				t.Fatal("not replay deterministic")
			}
		}
	}
}
func TestConservationBonusSharedSupplyAndInexhaustibleMoney(t *testing.T) {
	s := bonusScene(t, "base")
	s.gain(&s.Players[0], "conservation", 1)
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "money_10"})
	if s.Players[0].Money != 30 || contains(s.BonusTiles["5"], "money_10") || len(s.BonusTiles["5"]) != 1 {
		t.Fatal("tile plus fixed money or refilled")
	}
	s.Phase = "playing"
	s.Resolution = &Resolution{Player: 1, Action: "sponsors", Phase: "after", Closed: true}
	s.Players[1].Conservation = 4
	before := s.Players[1].Money
	s.gain(&s.Players[1], "conservation", 1)
	if _, err := Apply(s, Command{Kind: "choice", Player: 1, Choice: "money_10"}); err == nil {
		t.Fatal("same physical reward taken twice")
	}
	if _, err := Apply(s, Command{Kind: "choice", Player: 1, Choice: "reputation_2"}); err == nil {
		t.Fatal("took reward from CP8 at CP5")
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 1, Choice: "money"})
	if s.Players[1].Money != before+5 || len(s.BonusTiles["5"]) != 1 {
		t.Fatal("fixed option removes public tile")
	}
	s.Players[1].Conservation = 4
	s.gain(&s.Players[1], "conservation", 1)
	if len(s.Pending) > 0 {
		t.Fatal("same player reclaimed threshold")
	}
}
func TestBonusDrawThreeInterruptsRemainingTrackChoicesAndSurvivesSerialization(t *testing.T) {
	s := bonusScene(t, "base")
	s.gain(&s.Players[0], "conservation", 4)
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "draw_cards_3"})
	before := len(s.Players[0].Hand)
	s = chooseEffect(t, s, "take_in_range")
	if s.Pending[0].Kind != "effectInput" {
		t.Fatal("second threshold interrupted first bonus")
	}
	raw, _ := json.Marshal(s)
	var restored State
	if err := json.Unmarshal(raw, &restored); err != nil {
		t.Fatal(err)
	}
	s = &restored
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Slots: []int{0}})
	if s.Display[0] != "" {
		t.Fatal("reward refilled prematurely")
	}
	for i := 0; i < 2; i++ {
		s = chooseEffect(t, s, "take_in_range")
		s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "deck"})
	}
	if len(s.Players[0].Hand) != before+3 || s.Pending[0].Kind != "conservationBonus" || s.Pending[0].Count != 8 {
		t.Fatal("lost cards or second threshold", s.Pending)
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "money"})
	if s.Turn != 1 || s.Resolution != nil || len(s.ResolutionStack) != 0 {
		t.Fatal("did not restore outer action exactly once")
	}
}
func TestMarketingPaysPrintedLevelWithoutSponsorsSlide(t *testing.T) {
	s := bonusScene(t, "base")
	s.Players[0].Hand = []string{"223"}
	s.BonusTiles["5"] = []string{"marketing"}
	actions := append([]ActionCard{}, s.Players[0].Actions...)
	s.gain(&s.Players[0], "conservation", 1)
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "marketing"})
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Cards: []string{"223"}})
	if s.Players[0].Money != 17 || !contains(s.Players[0].Played, "223") || !reflect.DeepEqual(actions, s.Players[0].Actions) {
		t.Fatal("marketing used ordinary sponsor action cost/slide")
	}
}
func TestBonusUniversityTriggersSponsorsAndDevelopment(t *testing.T) {
	s := bonusScene(t, "base")
	s.Players[0].Played = []string{"208"}
	s.BonusTiles["5"] = []string{"university_1"}
	s.gain(&s.Players[0], "conservation", 1)
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "university_1"})
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "science"})
	s = sponsorPick(t, s, "208", "gain")
	s = sponsorPick(t, s, "208", "gain")
	if s.Players[0].Money != 24 || s.Players[0].Available != 1 || len(s.Players[0].Universities) != 1 {
		t.Fatal("free university spent worker or missed both icons")
	}
}

func TestFreeUniversityRewardsIncludeAvailableAnimalUniversities(t *testing.T) {
	for _, source := range []string{"track", "map"} {
		t.Run(source, func(t *testing.T) {
			s := bonusScene(t, "marine")
			s.Players[1].Universities = []string{"animal:bird"}
			switch source {
			case "track":
				s.BonusTiles["5"] = []string{"university_1"}
				s.gain(&s.Players[0], "conservation", 1)
				s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "university_1"})
			case "map":
				if handled, err := s.executeMapEffect(RuntimeEffect{Op: "gain_university", Source: "map"}); !handled || err != nil {
					t.Fatalf("map reward: handled=%v, err=%v", handled, err)
				}
			}
			input := s.Resolution.Input
			if input == nil || input.Kind != "free_university" || !contains(input.Cards, "animal:primate") || contains(input.Cards, "animal:bird") {
				t.Fatalf("wrong free university choices: %+v", input)
			}
			workers := s.Players[0].Available
			s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "animal:primate"})
			p := &s.Players[0]
			if !contains(p.Universities, "animal:primate") || p.Used["university:animal"] != 1 || p.Available != workers {
				t.Fatalf("free university did not claim the tile and marker without a worker")
			}
			for _, target := range s.developmentOptions(&s.Players[1], "university") {
				if target == "animal:predator" {
					t.Fatal("free reward bypassed the unavailable generic animal university marker")
				}
			}
		})
	}
}

func TestMarineOverflowChoiceAndPersistentHandLimit(t *testing.T) {
	s := bonusScene(t, "marine")
	s.Players[0].Reputation = 15
	setAction(&s.Players[0], "cards", 3, true)
	s.BonusTiles["reputation"] = []string{"snap_and_hand_limit_1"}
	s.gain(&s.Players[0], "reputation", 2)
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "snap_and_hand_limit_1"})
	if handLimit(&s.Players[0]) != 4 {
		t.Fatal("persistent hand limit not applied")
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Slots: []int{5}})
	if s.Players[0].Appeal != 1 || len(s.BonusTiles["reputation"]) != 0 {
		t.Fatal("tile should replace only one overflow appeal", s.Players[0].Appeal)
	}
	s.Players[0].Universities = []string{"hand"}
	if handLimit(&s.Players[0]) != 6 {
		t.Fatal("bonus did not stack with university")
	}
}
func TestMarineGrayWaiverIsSpentOnlyBySuccessfulAnimal(t *testing.T) {
	s := sponsorScene(t, "407")
	setAction(&s.Players[0], "animals", 2, false)
	s.Players[0].BonusTiles = []string{"ignore_animal_requirements_3"}
	s.Players[0].Money = 60
	d, _ := s.definition("407")
	d.Animal.Requirements = []string{"bear", "bear", "bear"}
	if s.animalConditions(&s.Players[0], d.Animal) == nil || s.animalConditionsWithAllowance(&s.Players[0], d.Animal, 3) != nil {
		t.Fatal("three missing prerequisites not waived")
	}
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "animals", Boost: 0})
	if _, err := Apply(s, Command{Kind: "choice", Player: 0, Cards: []string{"407"}, UseBonus: "ignore_animal_requirements_3", Enclosures: []int{999}}); err == nil {
		t.Fatal("waiver ignored housing")
	}
	if !s.Players[0].hasBonus("ignore_animal_requirements_3") {
		t.Fatal("rejected action consumed bonus")
	}
}

func TestMarketingSelfCleverWaitsForInterruptedSponsorsAction(t *testing.T) {
	s, err := NewExercise("bonus-marketing", 42)
	if err != nil {
		t.Fatal(err)
	}
	s.Players[0].Hand = []string{"205", "214"}
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "sponsors", Cards: []string{"205"}})
	s = chooseEffect(t, s, "gain") // 205's printed conservation is first.
	if s.Pending[0].Kind != "conservationBonus" {
		t.Fatal("fixture did not reach CP5")
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "marketing"})
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Cards: []string{"214"}})
	s = sponsorPick(t, s, "214", "gain") // Resolve its immediate appeal before returning to the interrupted action.
	if s.Resolution.Action != "sponsors" || len(s.Resolution.After) != 1 || s.Players[0].Actions[4].Kind != "sponsors" {
		t.Fatal("nested sponsor ran clever before outer action finished")
	}
	s = chooseEffect(t, s, "gain")
	s = sponsorPick(t, s, "208", "gain")
	if s.Players[0].Actions[0].Kind != "sponsors" {
		t.Fatal("outer action has not slid")
	}
	s = sponsorPick(t, s, "214", "optional_move_action_card")
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Target: "animals"})
	if s.Turn != 1 || s.Players[0].Actions[0].Kind != "animals" || s.Resolution != nil {
		t.Fatal("deferred nested clever lost or advanced twice")
	}
}
