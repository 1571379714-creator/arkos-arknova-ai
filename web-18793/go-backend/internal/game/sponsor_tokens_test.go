package game

import (
	"encoding/json"
	"reflect"
	"testing"
)

func TestBreedingMarkersStackAcrossSourcesWithoutPermanentIcons(t *testing.T) {
	s := supportScene(t)
	p := &s.Players[0]
	p.Played = append(p.Played, "215", "218")
	p.CardTokens = map[string]int{"215": 2, "218": 2}
	icons, _ := s.Icons(0)
	plan, err := s.checkSupportWithSubstitutions(0, "110", 1, "", false, []string{"215", "218"})
	if err != nil || plan.Metric != 4 {
		t.Fatal("two real predator icons plus one marker from each source", plan, err)
	}
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "association", Tasks: []Task{{Kind: "project", Target: "110", Tier: 1}}, SpendCardTokens: []string{"215", "218"}})
	after, _ := s.Icons(0)
	if !reflect.DeepEqual(icons, after) || s.Players[0].CardTokens["215"] != 1 || s.Players[0].CardTokens["218"] != 1 {
		t.Fatal("markers became icons or were spent incorrectly")
	}
}
func TestBreedingMarkerRestrictionsAndFailedCommandRollback(t *testing.T) {
	s := supportScene(t)
	p := &s.Players[0]
	p.Played = append(p.Played, "215", "218")
	p.CardTokens = map[string]int{"215": 2, "218": 0}
	for _, sources := range [][]string{{"215", "215"}, {"218"}, {"253"}, {"215"}} {
		before, _ := json.Marshal(s)
		_, err := Apply(s, Command{Kind: "action", Player: 0, Action: "association", Tasks: []Task{{Kind: "project", Target: "110", Tier: 0}}, SpendCardTokens: sources})
		if err == nil {
			t.Fatal("accepted invalid or insufficient markers", sources)
		}
		after, _ := json.Marshal(s)
		if string(before) != string(after) {
			t.Fatal("rejected support spent resources")
		}
	}
	for i := range s.Projects {
		if s.Projects[i].ID == "110" {
			s.Projects[i].Row = "published"
		}
	}
	if _, err := s.checkSupportWithSubstitutions(0, "110", 2, "", false, []string{"215"}); err == nil {
		t.Fatal("printed base card above board accepted marker")
	}
}
func TestBreedingSponsorsInitializeFiniteTokensAndGrayTileCanCombine(t *testing.T) {
	for _, id := range []string{"215", "218"} {
		s := sponsorScene(t, id)
		s.Players[0].Partners = []string{"africa", "asia"}
		s.Players[0].Universities = []string{"science"}
		s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "sponsors", Cards: []string{id}})
		if s.Players[0].CardTokens[id] != 2 {
			t.Fatal("missing initial markers", id)
		}
	}
	s := supportScene(t)
	p := &s.Players[0]
	p.Played = append(p.Played, "215", "218")
	p.CardTokens = map[string]int{"215": 2, "218": 2}
	p.BonusTiles = []string{"base_project_requirement_icon_1"}
	p.Played = append(remove(p.Played, "401"), "417") // One real predator, plus three separate substitutes.
	plan, err := s.checkSupportWithSubstitutions(0, "110", 1, "", true, []string{"215", "218"})
	if err != nil || plan.Metric != 4 {
		t.Fatal("three separate printed replacement sources did not stack", plan, err)
	}
}
func TestOkapiOwnIconUsesInitializedTokenAndPaidCardHasOwnContinuation(t *testing.T) {
	s, err := NewExercise("sponsor-okapi", 42)
	if err != nil {
		t.Fatal(err)
	}
	var cells []Hex
	for _, info := range Exercises() {
		if info.ID == "sponsor-okapi" {
			cells = info.SuggestedCells
		}
	}
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "sponsors", Cards: []string{"253"}, Cells: cells})
	if s.Players[0].CardTokens["253"] != 3 {
		t.Fatal("own icon sees uninitialized supply")
	}
	s = sponsorPick(t, s, "253", "optional_spend_token_and_play_sponsor")
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Cards: []string{"223"}})
	if s.Players[0].CardTokens["253"] != 2 || s.Players[0].Money != 17 {
		t.Fatal("payment or token consumption", s.Players[0])
	}
	if len(s.ResolutionStack) != 1 || s.ResolutionStack[0].Remaining != 0 || s.Players[0].Actions[4].Kind != "sponsors" {
		t.Fatal("reward stole outer action budget or slid early")
	}
	// Persist while the paid card's two science reactions are still pending.
	b, _ := json.Marshal(s)
	var restored State
	if err := json.Unmarshal(b, &restored); err != nil {
		t.Fatal(err)
	}
	s = sponsorPick(t, &restored, "208", "gain")
	s = sponsorPick(t, s, "208", "gain")
	if s.Players[0].Money != 21 {
		t.Fatal("new card's icons missed their immediate triggers")
	}
}
func TestOkapiInvalidPaidSponsorPreservesMoneyTokenAndChoice(t *testing.T) {
	s := sponsorScene(t, "253", "205")
	cells := sponsorPlacement(t, s, "253")
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "sponsors", Cards: []string{"253"}, Cells: cells})
	s = sponsorPick(t, s, "253", "optional_spend_token_and_play_sponsor")
	before, _ := json.Marshal(s)
	if _, err := Apply(s, Command{Kind: "choice", Player: 0, Cards: []string{"205"}}); err == nil {
		t.Fatal("paid sponsor bypassed missing science")
	}
	after, _ := json.Marshal(s)
	if string(before) != string(after) {
		t.Fatal("invalid reward spent marker or removed input")
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "skip"})
	if s.Players[0].CardTokens["253"] != 3 || s.Players[0].Money != 20 {
		t.Fatal("skipping consumed marker or money")
	}
}
