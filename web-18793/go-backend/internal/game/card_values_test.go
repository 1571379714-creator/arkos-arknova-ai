package game

import "testing"

func TestCardValuesAnimalPaymentSharesDiscountCalculation(t *testing.T) {
	s, err := NewExercise("sprint-chain", 88)
	if err != nil {
		t.Fatal(err)
	}
	s.Players[0].Played = []string{"229", "230"}
	s.Players[0].Partners = []string{"africa", "africa"}
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "animals"})
	value := s.Project(0).CardValues["401"].Cost
	if value == nil || value.Printed == value.Current {
		t.Fatal("missing current cost", value)
	}
	want := value.Printed
	for _, source := range value.Sources {
		want += source.Delta
	}
	if want != value.Current {
		t.Fatal("source deltas do not explain current cost")
	}
	before := s.Players[0].Money
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Cards: []string{"401"}, Enclosures: []int{1}})
	if before-s.Players[0].Money != value.Current {
		t.Fatal("projection differs from paid cost", before-s.Players[0].Money, value.Current)
	}
}

func TestCardValueRepeatedContinentIconsClampBeforeDisplayFee(t *testing.T) {
	s := sponsorScene(t)
	p := &s.Players[0]
	p.Partners = []string{"africa", "africa", "africa"}
	d := Definition{Animal: AnimalFacts{Cost: 15, Tags: []string{"africa", "africa"}}}
	v, err := s.animalAdmissionValue(p, d, nil, 4)
	if err != nil {
		t.Fatal(err)
	}
	if v.Current != 5 {
		t.Fatal("display fee was discounted", v)
	}
	found := false
	for _, source := range v.Sources {
		if source.Source == "partner:africa" && source.Delta == -18 {
			found = true
		}
	}
	if !found {
		t.Fatal("missing repeated continent/tile discount", v)
	}
}

func TestCardValuesFirstAnimalDiscountExpiresAndOptionsStayHidden(t *testing.T) {
	s := marineAnimalsScene(t, 3, 5, false, "405", "419")
	s = applyOK(t, s, Command{Kind: "action", Action: "animals"})
	v := s.Project(0).CardValues["405"].Cost
	if v == nil || v.Current != max(0, v.Printed-2) {
		t.Fatal("first-animal discount", v)
	}
	s = resolveGains(t, applyOK(t, s, Command{Kind: "choice", Cards: []string{"405"}, Enclosures: []int{1}}))
	v = s.Project(0).CardValues["419"].Cost
	if v == nil || v.Current != v.Printed {
		t.Fatal("first-animal discount leaked", v)
	}
	s = marineAnimalsScene(t, 3, 3, true, "405")
	s = applyOK(t, s, Command{Kind: "action", Action: "animals"})
	x := s.Project(0).CardValues["405"]
	if x.Cost.Current != x.Cost.Printed || len(x.Optional) != 0 {
		t.Fatal("optional extra payment became actual", x)
	}
	s.Resolution.Upgraded = false
	s.Resolution.Phase = "after"
	x = s.Project(0).CardValues["405"]
	if x.Cost.Current != x.Cost.Printed {
		t.Fatal("first discount appeared after the action", x)
	}
}

func TestCardValuesDisplayFeeOnlyDuringDirectPlayAndNoPrivateLeaks(t *testing.T) {
	s := marineAnimalsScene(t, 3, 3, true, "405")
	s.Display = []string{"419", "223"}
	s.Players[0].Reputation = 10
	s.Players[1].Hand = []string{"401"}
	base := s.Project(0).CardValues["419"].Cost.Current
	if _, exists := s.Project(0).CardValues["401"]; exists {
		t.Fatal("opponent hand leaked through value keys")
	}
	if s.Project(-1).CardValues != nil {
		t.Fatal("spectator got viewer-specific values")
	}
	s.Resolution = &Resolution{Player: 0, Action: "cards", Phase: "main", Upgraded: true, Remaining: 3}
	if s.Project(0).CardValues["419"].Cost.Current != base {
		t.Fatal("taking a card to hand charged a fee")
	}
	s.Resolution.Action = "animals"
	if s.Project(0).CardValues["419"].Cost.Current != base+1 {
		t.Fatal("direct display fee missing")
	}
	s.Resolution.Action = "sponsors"
	v := s.Project(0).CardValues["223"]
	if v.Cost == nil || v.Cost.Printed != 0 || v.Cost.Current != 2 {
		t.Fatal("sponsor folder fee missing", v)
	}
	s.Resolution.Input = &EffectInput{Kind: "marineSponsorFour"}
	if s.Project(0).CardValues["223"].Cost != nil {
		t.Fatal("optional taking window got an actual fee")
	}
}

func TestCardValuesHollywoodRequiresCompleteCoverage(t *testing.T) {
	s := marineSponsorsScene(t, 0, 2, false, "223")
	coverHollywood(s, "8")
	v := s.Project(0).CardValues["223"].Level
	d, _ := s.definition("223")
	if v == nil || v.Current != effectiveSponsorLevel(&s.Players[0], d) || v.Current != v.Printed-1 {
		t.Fatal("Hollywood current level", v)
	}
	s.Players[0].Enclosures = s.Players[0].Enclosures[:2]
	v = s.Project(0).CardValues["223"].Level
	if v.Current != v.Printed || len(v.Sources) != 0 {
		t.Fatal("unsatisfied Hollywood source shown", v)
	}
}
