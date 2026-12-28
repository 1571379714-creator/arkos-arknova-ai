package game

import (
	"reflect"
	"testing"
)

func associationOneScene(t *testing.T, up bool) *State {
	s := associationFourScene(t, 5, up)
	s.Players[0].Actions[4].Variant = 1
	return s
}
func finishAssociationRewards(t *testing.T, s *State) *State {
	t.Helper()
	for i := 0; i < 20 && s.Resolution != nil; i++ {
		if len(s.Pending) == 0 {
			t.Fatal("missing continuation")
		}
		c := Command{Kind: "choice"}
		switch s.Pending[0].Kind {
		case "upgrade", "milestone":
			c.Choice = "upgrade"
			c.Target = "cards"
		case "associationNext":
			c.Choice = "finish"
		case "effect":
			c.Choice = s.Resolution.Groups[0][0].ID
		case "effectInput":
			if s.Resolution.Input.Kind != "universitySearch" {
				t.Fatal("unexpected input", s.Resolution.Input)
			}
			c.Choice = "skip"
		default:
			t.Fatal("unexpected pending", s.Pending[0])
		}
		s = applyOK(t, s, c)
	}
	return s
}

func TestAssociationOneDuplicatePartnerFromReserveKeepsBoardAndSlotRewards(t *testing.T) {
	for _, up := range []bool{false, true} {
		s := associationOneScene(t, up)
		s.Players[0].Partners = []string{"africa"}
		s = applyOK(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "partner", Target: "africa"}}})
		if len(s.Players[0].Partners) != 2 || s.Players[0].Used["partner:africa"] != 0 || !s.developmentBoardAvailable("partner", "africa") {
			t.Fatal("took board tile or rejected duplicate")
		}
		icons, err := s.Icons(0)
		if err != nil || icons["africa"] != 2 {
			t.Fatal("duplicate provided icon missing", icons, err)
		}
		if s.Pending[0].Kind != "upgrade" {
			t.Fatal("second physical tile must grant the second-slot upgrade")
		}
		s = finishAssociationRewards(t, s)
		if s.Turn != 1 {
			t.Fatal("not completed")
		}
	}
}

func TestAssociationOneReserveCannotBorrowLastBoardTileOrCreateFifthTile(t *testing.T) {
	s := associationOneScene(t, true)
	s.Players[0].Partners = []string{"africa", "africa", "africa"}
	rejectUnchanged(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "partner", Target: "africa"}}})
	if !s.developmentBoardAvailable("partner", "africa") {
		t.Fatal("fourth tile should remain on board")
	}
	// The board tile was obtained first, leaving all remaining tiles in reserve.
	s.Players[0].Used["partner:africa"] = 1
	s = applyOK(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "partner", Target: "africa"}}})
	s = finishAssociationRewards(t, s)
	if len(s.Players[0].Partners) != 4 || s.Players[0].Conservation != 2 {
		t.Fatal("fourth physical slot reward")
	}
	for i := range s.Players {
		s.Players[i].Used = map[string]int{}
	}
	if s.developmentBoardAvailable("partner", "africa") || s.developmentSupplyRemaining("partner", "africa") != 0 {
		t.Fatal("break replenishment created a fifth tile")
	}
	if err := s.takePartner(&s.Players[1], "africa", true); err == nil {
		t.Fatal("ordinary task could take a nonexistent fifth tile")
	}
}

func TestAssociationOneOrdinaryUniversityDuplicatesOnlyOnLockedIIFace(t *testing.T) {
	for _, up := range []bool{false, true} {
		s := associationOneScene(t, up)
		s.Players[0].Universities = []string{"science"}
		cmd := Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "university", Target: "science"}}}
		if !up {
			rejectUnchanged(t, s, cmd)
			continue
		}
		s = applyOK(t, s, cmd)
		if s.Players[0].Used["university:science"] != 0 {
			t.Fatal("supply university consumed board tile")
		}
		icons, _ := s.Icons(0)
		if icons["science"] != 4 || s.Pending[0].Kind != "upgrade" {
			t.Fatal("duplicate science or physical slot reward missing")
		}
		s = finishAssociationRewards(t, s)
	}
	s := associationOneScene(t, true)
	s.Players[0].Universities = []string{"science"}
	s.Players[1].Universities = []string{"science", "science"}
	rejectUnchanged(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "university", Target: "science"}}})
	if handLimit(&Player{Universities: []string{"hand", "hand", "hand"}}) != 5 {
		t.Fatal("hand universities stacked")
	}
}

func TestAssociationOneMultipleAnimalUniversitiesKeepGenericAndUniqueTiles(t *testing.T) {
	s := associationOneScene(t, true)
	s.Players[0].Universities = []string{"animal:primate"}
	s.Players[1].Used["university:animal"] = 1
	s = applyOK(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "university", Target: "animal:bird"}}})
	if s.Players[0].Used["university:animal"] != 0 || !reflect.DeepEqual(s.Players[0].Universities, []string{"animal:primate", "animal:bird"}) {
		t.Fatal("unique university or generic marker changed")
	}
	s = restoreAssociationState(t, s)
	s = finishAssociationRewards(t, s)
	if s.animalUniversityAvailableFrom(&s.Players[1], "animal:bird", true) == nil {
		t.Fatal("specific university duplicated")
	}
	if s.animalUniversityAvailable(&s.Players[0], "animal:reptile") == nil {
		t.Fatal("free/ordinary reward inherited multiple-animal permission")
	}
}

func TestAssociationOneFreeRewardsDoNotInheritDuplicateOrSupplyPermission(t *testing.T) {
	s := associationOneScene(t, true)
	p := &s.Players[0]
	p.Partners = []string{"africa"}
	p.Universities = []string{"science"}
	s.Resolution = &Resolution{Player: 0, Action: "association", Variant: 1, Upgraded: true, Phase: "main"}
	if err := s.takePartner(p, "africa", true); err == nil {
		t.Fatal("nested free partner inherited duplicate permission")
	}
	if err := s.takeUniversity(p, "science"); err == nil {
		t.Fatal("nested free university inherited duplicate permission")
	}
	s.Players[1].Used["partner:asia"] = 1
	if err := s.takePartner(p, "asia", true); err == nil {
		t.Fatal("free reward took from reserve")
	}
	if err := s.takePartnerFrom(p, "asia", true, true); err != nil {
		t.Fatal("task could not use reserve while board empty", err)
	}
}

func TestRepeatedPartnersMultiplyEveryAnimalContinentIconDiscount(t *testing.T) {
	p := &Player{Partners: []string{"africa", "africa", "africa", "asia"}}
	if partnerDiscount(p, []string{"africa", "africa", "bird"}) != 18 {
		t.Fatal("double continent icon must get each matching tile's discount")
	}
	if AnimalCost(p, Card{Cost: 15, Tags: []string{"africa", "africa"}}) != 0 {
		t.Fatal("cost cannot become negative")
	}
	s, err := NewExercise("sprint-chain", 902)
	if err != nil {
		t.Fatal(err)
	}
	s.Players[0].Partners = []string{"africa", "africa"}
	before := s.Players[0].Money
	s = applyOK(t, s, Command{Kind: "action", Action: "animals", Cards: []string{"401"}, Enclosures: []int{1}})
	d, _ := s.definition("401")
	if s.Players[0].Money != before-max(0, d.Animal.Cost-6) {
		t.Fatal("production animal admission used only one partner")
	}
}
