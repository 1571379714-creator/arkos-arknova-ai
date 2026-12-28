package game

import (
	"encoding/json"
	"reflect"
	"testing"
)

func hypnosisWindow(t *testing.T, kind string, slot int, up bool) *State {
	t.Helper()
	s := sponsorScene(t)
	s.Options.Peaceful = false
	s.Players[0].Appeal, s.Players[1].Appeal = 6, 12
	s.Players[0].Money, s.Players[0].X = 100, 3
	setAction(&s.Players[1], kind, slot, up)
	s.Resolution = &Resolution{Player: 0, Action: "animals", Phase: "main", Remaining: 0, Played: 1}
	if _, err := s.executeHypnosis(RuntimeEffect{Source: "485", Op: "hypnosis", Amount: 3}); err != nil {
		t.Fatal(err)
	}
	if err := s.resumeResolution(); err != nil {
		t.Fatal(err)
	}
	s = chooseEffect(t, s, "hypnosis_execute")
	if s.Resolution.Input == nil || s.Resolution.Input.Kind != "hypnosisAction" {
		t.Fatal("missing borrowed card choice")
	}
	return s
}

func TestHypnosisLocksTieBeforeSourceAppealAndDefersUntilOriginalSlide(t *testing.T) {
	s := sponsorScene(t)
	s.Options.Peaceful = false
	s.Players[0].Appeal, s.Players[1].Appeal = 10, 10
	setAction(&s.Players[0], "animals", 2, false)
	setAction(&s.Players[1], "sponsors", 3, true)
	r := &Resolution{Player: 0, Action: "animals", Phase: "main", Remaining: 0, Played: 1}
	r.Groups = [][]RuntimeEffect{{r.effect("485", "hypnosis", 3, ""), r.effect("485", "gain", 8, "")}}
	r.Groups[0][1].Resource = "appeal"
	s.Resolution = r
	if err := s.resumeResolution(); err != nil {
		t.Fatal(err)
	}
	s = chooseEffect(t, s, "hypnosis")
	if !reflect.DeepEqual(s.Resolution.Input.Cards, []string{"0", "1"}) || s.Players[0].Actions[1].Kind != "animals" {
		t.Fatal("target selection did not precede appeal and slide")
	}
	s = applyOK(t, s, Command{Kind: "choice", Choice: "1"})
	s = chooseEffect(t, s, "gain")
	if s.Players[0].Appeal != 18 || s.Players[0].Actions[0].Kind != "animals" {
		t.Fatal("source appeal and original slide must precede borrowing")
	}
	s = chooseEffect(t, s, "hypnosis_execute")
	before := append([]ActionCard{}, s.Players[0].Actions...)
	money, otherMoney := s.Players[0].Money, s.Players[1].Money
	s = applyOK(t, s, Command{Kind: "choice", Action: "sponsors", Mode: "money"})
	if s.Players[0].Money != money+6 || s.Players[1].Money != otherMoney || !reflect.DeepEqual(before, s.Players[0].Actions) || s.Players[1].Actions[0].Kind != "sponsors" {
		t.Fatal("borrow must use locked target face, actor money and owner slide")
	}
}

func TestHypnosisRankingOptionalSelfMinimumAndImmunity(t *testing.T) {
	for _, tc := range []struct {
		name         string
		actor, other int
		immune       bool
		want         bool
	}{
		{"self", 15, 12, false, false}, {"minimum", 1, 4, false, false}, {"immune", 1, 12, true, false}, {"eligible", 6, 12, false, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := searchScene(t)
			s.Players[0].Appeal, s.Players[1].Appeal = tc.actor, tc.other
			if tc.immune {
				s.Players[1].Played = []string{"225"}
			}
			if _, err := s.executeHypnosis(RuntimeEffect{Source: "485", Op: "hypnosis"}); err != nil {
				t.Fatal(err)
			}
			if (len(s.Resolution.After) > 0) != tc.want {
				t.Fatal("wrong ranked target")
			}
		})
	}
	s := searchScene(t)
	s.Players[0].Appeal, s.Players[1].Appeal = 6, 6
	if _, err := s.executeHypnosis(RuntimeEffect{Source: "485", Op: "hypnosis"}); err != nil {
		t.Fatal(err)
	}
	s = applyOK(t, s, Command{Kind: "choice", Choice: "skip"})
	if len(s.Resolution.After) != 0 {
		t.Fatal("skip scheduled a borrowed action")
	}
	s = hypnosisWindow(t, "sponsors", 3, false)
	before := append([]ActionCard{}, s.Players[1].Actions...)
	s = applyOK(t, s, Command{Kind: "choice", Choice: "skip"})
	if !reflect.DeepEqual(before, s.Players[1].Actions) {
		t.Fatal("skipping borrowed action slid its card")
	}
}

func TestHypnosisOwnXBorrowedTokensAndMultipliersRemainSeparate(t *testing.T) {
	s := hypnosisWindow(t, "sponsors", 3, true)
	s.Players[1].Actions[2].Constricted = true
	s.Players[1].Actions[2].Venom = true
	s.Players[1].Multipliers = map[string]int{"sponsors": 2}
	s.Players[0].Multipliers = map[string]int{"sponsors": 1}
	for i, a := range s.Players[0].Actions {
		if a.Kind == "sponsors" {
			s.Players[0].Actions[i].Venom = true
		}
	}
	beforeOwn := append([]ActionCard{}, s.Players[0].Actions...)
	ownMoney, otherMoney, otherX := s.Players[0].Money, s.Players[1].Money, s.Players[1].X
	s = applyOK(t, s, Command{Kind: "choice", Action: "sponsors", Mode: "money", Boost: 2})
	if s.Players[0].Money != ownMoney+6-2 || s.Players[0].X != 1 || s.Players[1].Money != otherMoney || s.Players[1].X != otherX {
		t.Fatalf("borrowed constriction, own venom tax or actor resource ownership failed: own money %d (before %d), X %d", s.Players[0].Money, ownMoney, s.Players[0].X)
	}
	if s.Players[1].Actions[0].Kind != "sponsors" || s.Players[1].Actions[0].Constricted || s.Players[1].Actions[0].Venom || !reflect.DeepEqual(s.Players[0].Actions, beforeOwn) {
		t.Fatal("wrong physical card slid or cleared")
	}
	if s.Players[0].Multipliers["sponsors"] != 1 || s.Players[1].Multipliers["sponsors"] != 2 || s.VenomRemovedOwn {
		t.Fatal("borrow used multiplier or exempted actor's venom")
	}
}

func TestHypnosisTakeXIsAllowedAndCannotSpendXOrTakeAboveCap(t *testing.T) {
	s := hypnosisWindow(t, "build", 2, false)
	s.Players[0].X = 4
	s.Players[1].Actions[1].Venom = true
	rejectUnchanged(t, s, Command{Kind: "choice", Action: "build", Mode: "x", Boost: 1})
	before := append([]ActionCard{}, s.Players[0].Actions...)
	s = applyOK(t, s, Command{Kind: "choice", Action: "build", Mode: "x"})
	if s.Players[0].X != 5 || s.Players[1].Actions[0].Kind != "build" || s.Players[1].Actions[0].Venom || !reflect.DeepEqual(before, s.Players[0].Actions) {
		t.Fatal("borrowed take X did not clear and slide owner's card")
	}
	s = hypnosisWindow(t, "build", 2, false)
	s.Players[0].X = 5
	rejectUnchanged(t, s, Command{Kind: "choice", Action: "build", Mode: "x"})
	rejectUnchanged(t, s, Command{Kind: "choice", Action: "association", Mode: "x"})
}

func TestHypnosisBuildIIUsesBorrowedFaceOnActorsMap(t *testing.T) {
	s := hypnosisWindow(t, "build", 3, true)
	for i, a := range s.Players[0].Actions {
		if a.Kind == "build" {
			s.Players[0].Actions[i].Upgraded = false
		}
	}
	s.Players[0].Enclosures = nil
	var cell Hex
	found := false
	for _, c := range boardFor(&s.Players[0]) {
		if !c.Restricted || c.Terrain != "land" {
			continue
		}
		for _, seed := range boardFor(&s.Players[0]) {
			if seed.Terrain == "land" && !seed.Restricted && adjacent(c.Hex, seed.Hex) {
				s.Players[0].Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: []Hex{seed.Hex}}}
				if ValidateBuild(&s.Players[0], []Hex{c.Hex}, true) == nil {
					cell, found = c.Hex, true
					break
				}
			}
		}
		if found {
			break
		}
	}
	if !found {
		t.Fatal("need restricted cell beside legal seeded enclosure")
	}
	before := append([]ActionCard{}, s.Players[0].Actions...)
	s = applyOK(t, s, Command{Kind: "choice", Action: "build"})
	if s.Resolution.Borrow == nil || !s.Resolution.Upgraded || s.Resolution.Power != 3 {
		t.Fatal("borrowed Build II was not locked")
	}
	s = applyOK(t, s, Command{Kind: "choice", Buildings: []Building{{Kind: "enclosure", Cells: []Hex{cell}}}})
	if len(s.Players[0].Enclosures) != 2 || !reflect.DeepEqual(before, s.Players[0].Actions) {
		t.Fatal("borrowed Build II did not place on actor map without replacing row")
	}
}

func TestHypnosisAnimalsIIRequirementAndOwnUpgradeRemainSeparate(t *testing.T) {
	s := hypnosisWindow(t, "animals", 2, true)
	s.Players[0].Hand = []string{"426"}
	for i, a := range s.Players[0].Actions {
		if a.Kind == "animals" {
			s.Players[0].Actions[i].Upgraded = false
		}
	}
	d, err := s.definition("426")
	if err != nil {
		t.Fatal(err)
	}
	s.Players[0].Enclosures = nil
	if err = seedAnimalEnclosure(&s.Players[0], d.Animal); err != nil {
		t.Fatal(err)
	}
	s = applyOK(t, s, Command{Kind: "choice", Action: "animals"})
	before := append([]ActionCard{}, s.Players[0].Actions...)
	s = applyOK(t, s, Command{Kind: "choice", Cards: []string{"426"}, Enclosures: []int{s.Players[0].Enclosures[0].ID}})
	if !contains(s.Players[0].Played, "426") || !reflect.DeepEqual(before, s.Players[0].Actions) {
		t.Fatal("Animals II condition must use borrowed face without upgrading actor card")
	}
}

func TestHypnosisAssociationIFaceCannotUseActorsUpgradedCapacity(t *testing.T) {
	s := hypnosisWindow(t, "association", 3, false)
	for i, a := range s.Players[0].Actions {
		if a.Kind == "association" {
			s.Players[0].Actions[i].Upgraded = true
		}
	}
	s.Players[0].Partners = []string{"africa", "europe"}
	s = applyOK(t, s, Command{Kind: "choice", Action: "association"})
	rejectUnchanged(t, s, Command{Kind: "choice", Tasks: []Task{{Kind: "partner", Target: "asia"}}})
	if s.Resolution.Upgraded {
		t.Fatal("borrowed Association I inherited actor II")
	}
}

func TestHypnosisSerializationAndNestedIndependentActionRestoreOwner(t *testing.T) {
	s := hypnosisWindow(t, "association", 3, false)
	s.Players[1].Actions[2].Variant = 4
	s.Players[0].Available = 0
	beforeBorrow := append([]ActionCard{}, s.Players[0].Actions...)
	// Association 4 I supplies an actual deferred additional action. X raises
	// the borrowed slot3 to its strength5 threshold; the actor has no workers.
	s = applyOK(t, s, Command{Kind: "choice", Action: "association", Mode: "determination", Boost: 2})
	if !reflect.DeepEqual(s.Players[0].Actions, beforeBorrow) || s.Players[1].Actions[0].Kind != "association" {
		t.Fatal("borrowed association must slide only the owner before determination")
	}
	s = chooseEffect(t, s, "determination")
	s = restoreAssociationState(t, s)
	beforeTarget := append([]ActionCard{}, s.Players[1].Actions...)
	money := s.Players[0].Money
	sponsorPower, sponsorII := action(&s.Players[0], "sponsors")
	wantIncome := sponsorPower
	if sponsorII {
		wantIncome *= 2
	}
	s = applyOK(t, s, Command{Kind: "choice", Action: "sponsors", Mode: "money"})
	if !reflect.DeepEqual(beforeTarget, s.Players[1].Actions) || s.Players[0].Actions[0].Kind != "sponsors" || s.Players[0].Money != money+wantIncome || s.Turn != 1 {
		t.Fatal("nested own action must use and slide actor's row exactly once")
	}
	// Snapshot remains deep-copyable and replayable with actor/owner intact.
	raw, err := json.Marshal(s)
	if err != nil {
		t.Fatal(err)
	}
	var restored State
	if err = json.Unmarshal(raw, &restored); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(s.Players, restored.Players) {
		t.Fatal("serialized borrowed continuation changed rows")
	}
}

func TestHypnosisCardsThreeIISnapsTwoWithoutChangingOwnFace(t *testing.T) {
	s := hypnosisWindow(t, "cards", 3, true)
	s.Players[1].Actions[2].Variant = 3
	for i, a := range s.Players[0].Actions {
		if a.Kind == "cards" {
			s.Players[0].Actions[i].Upgraded = false
		}
	}
	s.Players[0].Hand = nil
	beforeOwn := append([]ActionCard{}, s.Players[0].Actions...)
	ids := []string{s.Display[0], s.Display[5]}
	s = applyOK(t, s, Command{Kind: "choice", Action: "cards", Mode: "snap", Boost: 2, Slots: []int{0, 5}})
	if !contains(s.Players[0].Hand, ids[0]) || !contains(s.Players[0].Hand, ids[1]) || !reflect.DeepEqual(s.Players[0].Actions, beforeOwn) || s.Players[1].Actions[0].Kind != "cards" {
		t.Fatal("borrowed Cards 3 II did not snap both cards to actor's hand")
	}
}

func TestHypnosisAssociationThreeIIDonationQuotesBorrowedVariant(t *testing.T) {
	s := hypnosisWindow(t, "association", 3, true)
	s.Players[1].Actions[2].Variant = 3
	s.Players[0].Reputation, s.Players[0].Conservation = 0, 0
	s.Players[0].Money = 10
	s.Players[0].X = 3
	s.Donations = []int{1}
	beforeOwn := append([]ActionCard{}, s.Players[0].Actions...)
	s = applyOK(t, s, Command{Kind: "choice", Action: "association"})
	s = restoreAssociationState(t, s)
	s = applyOK(t, s, Command{Kind: "choice", Tasks: []Task{{Kind: "reputation"}}})
	s = resolveGains(t, s)
	if s.Project(0).Players[0].DonationCost != 2 || s.Project(1).Players[0].DonationCost != 2 {
		t.Fatal("public donation quote ignored borrowed Association 3 II or own X")
	}
	s = applyOK(t, s, Command{Kind: "choice", Choice: "donate"})
	if s.Players[0].Money != 8 || s.Players[0].X != 3 || !reflect.DeepEqual(s.Players[0].Actions, beforeOwn) || s.Players[1].Actions[0].Kind != "association" {
		t.Fatal("borrowed donation consumed wrong resources or slid actor card")
	}
}

func TestHypnosisMap12UsesActorDevelopmentAndBorrowedConstriction(t *testing.T) {
	s := mapped(t, "12")
	p := &s.Players[0]
	p.Universities = []string{"hand", "science"}
	p.Workers = 3
	p.Actions[0].Constricted = true
	if got := borrowedSlotPower(p, 0, ActionCard{Kind: "sponsors"}); got != 3 {
		t.Fatalf("actor map12 slot1=%d, want3", got)
	}
	if got := borrowedSlotPower(p, 0, ActionCard{Kind: "sponsors", Constricted: true}); got != 1 {
		t.Fatalf("borrowed constriction=%d, want1", got)
	}
}

func TestHypnosisActualAnimalAdmissionAndAfterActionFlow(t *testing.T) {
	s, err := NewExercise("peaceful-hypnosis", 78)
	if err != nil {
		t.Fatal(err)
	}
	s.Options.Peaceful = false
	s.Players[1].Appeal = 20
	setAction(&s.Players[1], "sponsors", 3, false)
	s = applyOK(t, s, Command{Kind: "action", Action: "animals", Cards: []string{"485"}, Enclosures: []int{1}})
	s = chooseEffect(t, s, "hypnosis")
	s = resolveGains(t, s)
	s = chooseEffect(t, s, "hypnosis_execute")
	s = applyOK(t, s, Command{Kind: "choice", Action: "sponsors", Mode: "money"})
	if !contains(s.Players[0].Played, "485") || s.Players[1].Actions[0].Kind != "sponsors" || s.Turn != 1 {
		t.Fatal("actual animal did not complete source and borrowed action")
	}
}
