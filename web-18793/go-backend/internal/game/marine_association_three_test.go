package game

import "testing"

func associationThreeScene(t *testing.T, power int, up bool) *State {
	s := associationFourScene(t, power, up)
	s.Players[0].Actions[power-1].Variant = 3
	s.Players[0].X = 0
	return s
}

func TestAssociationThreeIRequiresStrictSurplusAndSuccessfulTask(t *testing.T) {
	for _, task := range []Task{{Kind: "reputation"}, {Kind: "partner", Target: "africa"}, {Kind: "university", Target: "science"}} {
		cost := map[string]int{"reputation": 2, "partner": 3, "university": 4}[task.Kind]
		for _, up := range []bool{false, true} {
			for _, boost := range []int{0, 1} {
				s := associationThreeScene(t, cost, up)
				s.Players[0].X = boost
				s = applyOK(t, s, Command{Kind: "action", Action: "association", Boost: boost, Tasks: []Task{task}})
				s = resolveGains(t, s)
				want := 0
				if !up && boost == 1 {
					want = 1
				}
				if s.Players[0].X != want || s.Players[0].Available != 3 {
					t.Fatalf("task=%s up=%v boost=%d: X=%d", task.Kind, up, boost, s.Players[0].X)
				}
			}
		}
	}
	s := associationThreeScene(t, 5, false)
	s.Players[0].Available = 0
	rejectUnchanged(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "reputation"}}})
	s = associationThreeScene(t, 5, false)
	s.Players[0].X = 5
	s = resolveGains(t, applyOK(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "reputation"}}}))
	if s.Players[0].X != 5 || s.Turn != 1 {
		t.Fatal("surplus reward must obey cap without forbidding a legal task")
	}
}

func TestAssociationThreeIUsesActualProjectCostAndLocksFaceThroughRewards(t *testing.T) {
	for _, vet := range []bool{false, true} {
		s := supportScene(t)
		s.Ruleset = "marine"
		power := 5
		if vet {
			power = 4
		}
		setAction(&s.Players[0], "association", power, false)
		s.Players[0].Actions[power-1].Variant = 3
		s.Players[0].X = 0
		if vet {
			s.Players[0].Played = append(s.Players[0].Played, "203")
		}
		s = applyOK(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "project", Target: "110", Tier: 2}}})
		s = restoreAssociationState(t, s)
		// Complete the project reward first and upgrade the very card being used.
		s = chooseEffect(t, s, "group")
		s = chooseEffect(t, s, "gain")
		s = applyOK(t, s, Command{Kind: "choice", Choice: "upgrade", Target: "association"})
		s = chooseEffect(t, s, "project_cube")
		s = applyOK(t, s, Command{Kind: "choice", Choice: "income_money_5"})
		if s.Players[0].X != 0 || s.Resolution != nil || s.Turn != 1 || !s.Players[0].Actions[0].Upgraded {
			t.Fatal("wrong actual task requirement or face changed mid-action", vet, s.Players[0].X)
		}
	}
	s := associationThreeScene(t, 5, false)
	s.Players[0].Reputation = 3
	s = applyOK(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "reputation"}}})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "upgrade", Target: "association"})
	s = resolveGains(t, s)
	if s.Players[0].X != 1 || s.Turn != 1 {
		t.Fatal("milestone must resume the locked I reward")
	}
}

func TestAssociationThreeIIDonationUsesCurrentUnspentXAndPublicSlot(t *testing.T) {
	for _, auto := range []bool{false, true} {
		for _, boost := range []int{0, 1, 3} {
			s := associationThreeScene(t, 2, true)
			s.Players[0].X, s.Players[0].Money = 3, 10
			s.Donations = []int{1} // The next public space costs five.
			s = applyOK(t, s, Command{Kind: "action", Action: "association", Boost: boost, Donate: auto, Tasks: []Task{{Kind: "reputation"}}})
			cost := 5 - (3 - boost)
			if !auto {
				if s.Project(0).Players[0].DonationCost != cost || s.Project(1).Players[0].DonationCost != cost {
					t.Fatal("public donation quote does not match current X")
				}
				s = restoreAssociationState(t, s)
				s = applyOK(t, s, Command{Kind: "choice", Choice: "donate"})
			}
			if s.Players[0].Money != 10-cost || s.Players[0].X != 3-boost || s.Players[0].Conservation != 1 || len(s.Donations) != 2 || s.Resolution != nil || s.Turn != 1 {
				t.Fatal("donation used spent X, consumed held X, or left tasks open", auto, boost)
			}
		}
	}
}

func TestAssociationThreeIIDiscountStacksClampsAndDoesNotApplyJustForOwningCard(t *testing.T) {
	s := associationThreeScene(t, 5, true)
	s.Players[0].Played = []string{"201", "273"} // Two science icons discount by two.
	s.Players[0].X, s.Players[0].Money = 4, 0
	s.Donations = []int{1}
	if s.Project(0).Players[0].DonationCost != 3 {
		t.Fatal("owning Association 3 discounted an unrelated donation")
	}
	s = applyOK(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "reputation"}}})
	if s.Project(0).Players[0].DonationCost != 0 {
		t.Fatal("discounts did not stack or clamp")
	}
	s = applyOK(t, s, Command{Kind: "choice", Choice: "donate"})
	if s.Players[0].Money != 0 || s.Players[0].X != 4 || len(s.Donations) != 2 {
		t.Fatal("free donation must occupy the space without consuming X")
	}
	s = associationThreeScene(t, 5, true)
	s.Players[0].X = 1
	s.Players[0].Money = 0
	s = applyOK(t, s, Command{Kind: "action", Action: "association"})
	rejectUnchanged(t, s, Command{Kind: "choice", Choice: "donate"})
	s = applyOK(t, s, Command{Kind: "choice", Tasks: []Task{{Kind: "reputation"}}})
	rejectUnchanged(t, s, Command{Kind: "choice", Choice: "donate"})
	// A newly acquired X is counted when donating, not at action selection.
	if err := s.gain(&s.Players[0], "x", 1); err != nil {
		t.Fatal(err)
	}
	if s.Project(0).Players[0].DonationCost != 0 {
		t.Fatal("quote cached X at action start")
	}
	s = applyOK(t, s, Command{Kind: "choice", Choice: "donate"})
	if s.Players[0].X != 2 {
		t.Fatal("donation spent X")
	}
}

func TestAssociationThreeRepeatedExecutionsAndXAlternative(t *testing.T) {
	for _, up := range []bool{false, true} {
		s := associationThreeScene(t, 5, up)
		s.Players[0].X = 2
		s.Players[0].Multipliers = map[string]int{"association": 1}
		s = applyOK(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "reputation"}}})
		s = resolveGains(t, s)
		if up {
			s = applyOK(t, s, Command{Kind: "choice", Choice: "donate"})
		}
		if s.Resolution.Input.Kind != "repeatAction" || s.Players[0].Actions[4].Kind != "association" {
			t.Fatal("slid before repeat")
		}
		s = restoreAssociationState(t, s)
		s = applyOK(t, s, Command{Kind: "choice", Tasks: []Task{{Kind: "partner", Target: "africa"}}})
		s = resolveGains(t, s)
		if up {
			s = applyOK(t, s, Command{Kind: "choice", Choice: "donate"})
			s = applyOK(t, s, Command{Kind: "choice", Choice: "upgrade", Target: "cards"})
		}
		if !up && s.Players[0].X != 4 {
			t.Fatal("I must award once for each qualifying execution")
		}
		if up && (s.Players[0].X != 2 || s.Players[0].Money != 17 || len(s.Donations) != 2) {
			t.Fatal("II repeated donation did not reprice public slot")
		}
		if s.Turn != 1 || s.Players[0].Actions[0].Kind != "association" {
			t.Fatal("repeat ended incorrectly")
		}
		s = associationThreeScene(t, 5, up)
		s = applyOK(t, s, Command{Kind: "action", Action: "association", Mode: "x"})
		if s.Players[0].X != 1 || s.Players[0].Available != 4 || s.Resolution != nil {
			t.Fatal("take X executed printed ability")
		}
	}
}

func TestAssociationThreeNestedDonationUsesGenericPrice(t *testing.T) {
	s := associationThreeScene(t, 5, true)
	s.Players[0].X = 2
	s = applyOK(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "reputation"}}})
	s.Pending = nil
	s.input("sponsorDonation", "273", 1, nil)
	s = applyOK(t, s, Command{Kind: "choice", Choice: "donate"})
	if len(s.Donations) != 1 || s.Players[0].Money != 18 || s.Players[0].X != 2 {
		t.Fatal("nested donation must use its own generic price")
	}
}
