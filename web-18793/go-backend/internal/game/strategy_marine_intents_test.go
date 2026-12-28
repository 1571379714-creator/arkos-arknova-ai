package game

import "testing"

func TestStrategyMarineAnimalWaiverUsesPrintedRequirement(t *testing.T) {
	for _, up := range []bool{false, true} {
		power := 5
		if up {
			power = 3
		}
		s := marineAnimalsScene(t, 1, power, up, "420", "419")
		requireStrategyCandidate(t, s, func(c Command) bool {
			return c.Action == "animals" && contains(c.Cards, "420") && c.AnimalWaiver && c.AnimalWaiverRequirement == "europe"
		})
		s = applyOK(t, s, Command{Kind: "action", Action: "animals"})
		c := requireStrategyCandidate(t, s, func(c Command) bool {
			return contains(c.Cards, "420") && c.AnimalWaiver && c.AnimalWaiverRequirement == "europe"
		})
		s = applyOK(t, s, c)
		if !s.Resolution.AnimalWaiver || s.Resolution.Remaining != 0 || !contains(s.Players[0].Played, "420") {
			t.Fatal("waived admission did not commit the legal single-animal mode")
		}
	}
}

func TestStrategyMarineAnimalWaiverHonorsBoostAndLockedThreshold(t *testing.T) {
	s := marineAnimalsScene(t, 1, 4, false, "420")
	s.Players[0].X = 1
	requireStrategyCandidate(t, s, func(c Command) bool {
		return c.Action == "animals" && c.Boost == 1 && c.AnimalWaiver && contains(c.Cards, "420")
	})
	s = applyOK(t, s, Command{Kind: "action", Action: "animals"})
	for _, c := range strategyCandidates(s, 0) {
		if c.AnimalWaiver {
			t.Fatal("unused X changed the already locked action threshold")
		}
	}
	s.Resolution.Power = 5
	s.Resolution.Played = 1
	for _, c := range strategyAnimals(s, &s.Players[0]) {
		if c.AnimalWaiver {
			t.Fatal("waiver offered after the first admission")
		}
	}
}

func TestStrategyMarineSponsorCouponCanPayForSecondCard(t *testing.T) {
	s := marineSponsorsScene(t, 3, 3, true, "405", "223", "225")
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors"})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "discount", Discard: []string{"405"}})
	s = resolveGains(t, applyOK(t, s, Command{Kind: "choice", Cards: []string{"223"}}))
	if s.Resolution.Remaining != 1 || !s.Resolution.SponsorDiscountAvailable {
		t.Fatal("fixture must retain its coupon with only one level remaining")
	}
	c := requireStrategyCandidate(t, s, func(c Command) bool { return contains(c.Cards, "225") && c.SponsorDiscount })
	s = applyOK(t, s, c)
	if s.Resolution.SponsorDiscountAvailable || s.Resolution.Remaining != 0 || !contains(s.Players[0].Played, "225") {
		t.Fatal("coupon did not enable the second legal card")
	}
}

func TestStrategyMarineSponsorCouponCanEnableFirstCard(t *testing.T) {
	s := marineSponsorsScene(t, 3, 1, true, "405", "225")
	c := requireStrategyCandidate(t, s, func(c Command) bool {
		return c.Action == "sponsors" && c.Mode == "" && len(c.Cards) == 0 && c.Boost == 0
	})
	s = applyOK(t, s, c)
	for _, candidate := range strategyCandidates(s, 0) {
		if candidate.Choice == "skip" || candidate.Choice == "money" && len(candidate.Discard) == 1 {
			t.Fatal("before-window candidate would leave the mandatory first card unplayable")
		}
	}
	c = requireStrategyCandidate(t, s, func(c Command) bool { return c.Choice == "discount" && contains(c.Discard, "405") })
	s = applyOK(t, s, c)
	requireStrategyCandidate(t, s, func(c Command) bool { return contains(c.Cards, "225") && c.SponsorDiscount })
}

func TestStrategyMarineSponsorCouponExcludesNestedMarketing(t *testing.T) {
	s := marineSponsorsScene(t, 3, 3, true, "405", "223")
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors"})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "discount", Discard: []string{"405"}})
	s.Pending = nil
	if err := s.executeEffect(RuntimeEffect{Source: "marketing", Op: "marketing"}); err != nil {
		t.Fatal(err)
	}
	for _, c := range strategyCandidates(s, 0) {
		if c.SponsorDiscount {
			t.Fatal("ordinary coupon leaked into a paid marketing opportunity")
		}
	}
}
