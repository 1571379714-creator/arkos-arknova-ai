package game

import "testing"

func marineSponsorsScene(t *testing.T, variant, power int, up bool, ids ...string) *State {
	s := sponsorScene(t, ids...)
	setAction(&s.Players[0], "sponsors", power, up)
	s.Players[0].Actions[power-1].Variant = variant
	return s
}

func TestMarineSponsorsTwoMoneyModeBothFacesAndRepeat(t *testing.T) {
	for _, up := range []bool{false, true} {
		s := marineSponsorsScene(t, 2, 2, up)
		s.Players[0].Multipliers = map[string]int{"sponsors": 1}
		s = applyOK(t, s, Command{Kind: "action", Action: "sponsors", Mode: "money"})
		gain := 5
		if up {
			gain = 9
		}
		if s.Players[0].Money != 20+gain || s.Break != 2 || s.Resolution.Input.Kind != "repeatAction" {
			t.Fatal("first execution", s.Players[0].Money)
		}
		s = restoreAssociationState(t, s)
		s = applyOK(t, s, Command{Kind: "choice", Mode: "money"})
		if s.Players[0].Money != 20+2*gain || s.Break != 4 || s.Turn != 1 || s.Players[0].Actions[0].Kind != "sponsors" {
			t.Fatal("bonus not renewed for second execution")
		}
	}
	s := marineSponsorsScene(t, 2, 5, true)
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors", Mode: "x"})
	if s.Players[0].Money != 20 {
		t.Fatal("taking X ran printed bonus")
	}
}

func TestMarineSponsorsTwoIconIncomePaysLaterPublicCardOnce(t *testing.T) {
	s := marineSponsorsScene(t, 2, 5, true, "223")
	s.Players[0].Played = []string{"208"}
	s.Players[0].Money = 0
	s.Players[0].Reputation = 2
	s.Display = []string{"201", "205"}
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors", Cards: []string{"223"}})
	rejectUnchanged(t, s, Command{Kind: "choice", Cards: []string{"205"}})
	s = sponsorPick(t, s, "208", "gain")
	if s.Players[0].Money != 7 || !s.Resolution.SponsorMoneyBonusUsed {
		t.Fatal("first receipt must immediately add5")
	}
	s = restoreAssociationState(t, s)
	s = sponsorPick(t, s, "208", "gain")
	if s.Players[0].Money != 9 {
		t.Fatal("second icon paid bonus again")
	}
	s = applyOK(t, s, Command{Kind: "choice", Cards: []string{"205"}})
	s = sponsorPick(t, s, "208", "gain")
	s = resolveGains(t, s)
	if s.Players[0].Money != 9 || s.Players[0].Reputation != 4 || s.Players[0].Conservation != 1 || s.Turn != 1 {
		t.Fatal("public price/third receipt/order incorrect", s.Players[0])
	}
}

func TestMarineSponsorsTwoZeroAndOpponentMoneyDoNotQualify(t *testing.T) {
	for _, small := range []bool{false, true} {
		s := marineSponsorsScene(t, 2, 5, false, "228")
		s.Players[0].Reputation = 3
		if small {
			s.Players[0].Played = []string{"405"}
		}
		s = applyOK(t, s, Command{Kind: "action", Action: "sponsors", Cards: []string{"228"}})
		s = sponsorPick(t, s, "228", "gain")
		want := 20
		if small {
			want = 25
		}
		if s.Players[0].Money != want || s.Turn != 1 {
			t.Fatal("zero/positive current small count", small, s.Players[0].Money)
		}
	}
	s := marineSponsorsScene(t, 2, 5, false, "222")
	s.Players[0].Played = []string{"201"}
	s.Players[1].Actions[0].Variant = 2
	s.Players[1].Actions[0].Kind = "sponsors"
	before := s.Players[1].Money
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors", Cards: []string{"222"}})
	s = sponsorPick(t, s, "222", "paired_gains")
	if s.Players[0].Money != 20 || s.Players[1].Money != before+2 || s.Turn != 1 {
		t.Fatal("opponent receipt activated sponsor2", s.Players)
	}
	// A different player's 208 trigger is also an opponent receipt.
	s = marineSponsorsScene(t, 2, 3, false, "223")
	s.Players[1].Played = []string{"208"}
	before = s.Players[1].Money
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors", Cards: []string{"223"}})
	if s.Players[0].Money != 20 || s.Players[1].Money != before+4 {
		t.Fatal("other player's icon income")
	}
}

func TestMarineSponsorsTwoLockedFaceAndConsecutiveCoverage(t *testing.T) {
	s := marineSponsorsScene(t, 2, 5, false, "208")
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors", Cards: []string{"208"}})
	s.Players[0].Actions[4].Upgraded = true
	s = sponsorPick(t, s, "208", "gain") // The on-play appeal may precede the money trigger.
	s = sponsorPick(t, s, "208", "gain")
	if s.Players[0].Money != 25 {
		t.Fatal("used live II instead of locked I")
	}
	for _, up := range []bool{false, true} {
		s = marineSponsorsScene(t, 2, 5, up)
		s.Resolution = &Resolution{Player: 0, Action: "sponsors", Variant: 2, Phase: "main", Closed: true, Upgraded: up}
		if err := s.placementRewardsRepeated(&s.Players[0], []Hex{{4, 0}}, 2); err != nil {
			t.Fatal(err)
		}
		if err := s.resumeResolution(); err != nil {
			t.Fatal(err)
		}
		s = chooseEffect(t, s, "repeat_map_bonus")
		s = chooseEffect(t, s, "gain")
		want := 33
		if up {
			want = 35
		}
		if s.Players[0].Money != want {
			t.Fatal("first coverage receipt", s.Players[0].Money)
		}
		s = restoreAssociationState(t, s)
		s = chooseEffect(t, s, "gain")
		if s.Players[0].Money != want+10 || s.Turn != 1 {
			t.Fatal("copied action bonus instead of only coverage")
		}
	}
}

func TestMarineSponsorsTwoNestedPaidCardSharesOuterAllowance(t *testing.T) {
	s := marineSponsorsScene(t, 2, 5, true, "223", "208")
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors", Cards: []string{"223"}})
	// This is the same helper used by marketing and the okapi trigger. It must
	// remain a reward window, not become another Sponsors2 execution.
	if err := s.playPaidSponsor(Command{Cards: []string{"208"}}, "marketing"); err != nil {
		t.Fatal(err)
	}
	s.Pending = nil
	if err := s.resumeResolution(); err != nil {
		t.Fatal(err)
	}
	s = sponsorPick(t, s, "208", "gain")
	s = restoreAssociationState(t, s)
	s = sponsorPick(t, s, "208", "gain")
	if s.Players[0].Money != 23 || s.Resolution.Action != "sponsors" || s.Resolution.Remaining != 3 || !s.Resolution.SponsorMoneyBonusUsed {
		t.Fatal("nested money not attributed to outer action", s.Players[0].Money)
	}
}

func TestMarineSponsorsTwoStopsAtOtherExecutionAndAfterPhase(t *testing.T) {
	for _, action := range []string{"animals", "cards", "association", "build", "break"} {
		s := marineSponsorsScene(t, 2, 5, true)
		parent := &Resolution{Player: 0, Action: "sponsors", Variant: 2, Phase: "main"}
		s.ResolutionStack = []*Resolution{parent, {Player: 0, Action: action, Phase: "main"}}
		s.Resolution = &Resolution{Player: 0, Action: "track_bonus", Phase: "after"}
		if err := s.gain(&s.Players[0], "money", 4); err != nil {
			t.Fatal(err)
		}
		if s.Players[0].Money != 24 || parent.SponsorMoneyBonusUsed {
			t.Fatal("fell through independent execution", action)
		}
	}
	s := marineSponsorsScene(t, 2, 5, true)
	s.Resolution = &Resolution{Player: 0, Action: "sponsors", Variant: 2, Phase: "after"}
	_ = s.gain(&s.Players[0], "money", 4)
	if s.Players[0].Money != 24 {
		t.Fatal("after-action income counted")
	}
}

func TestMarineSponsorsTwoImmediateMarkedCardReceiptBelongsToItsOwner(t *testing.T) {
	for _, owner := range []int{0, 1} {
		s := marineSponsorsScene(t, 2, 5, true, "201")
		s.Display, s.DisplayMarks = []string{"417"}, map[string]int{"417": owner}
		s = applyOK(t, s, Command{Kind: "action", Action: "sponsors", Cards: []string{"201"}})
		s = sponsorPick(t, s, "201", "choose_card_source")
		s = applyOK(t, s, Command{Kind: "choice", Slots: []int{0}})
		want := 20
		if owner == 0 {
			want = 27
		}
		if s.Players[0].Money != want {
			t.Fatal("mark-related money attributed to wrong execution owner", owner, s.Players[0].Money)
		}
	}
}

func TestMarineSponsorsOneBeforeRepExpandsRangeAndCannotExchangeAgain(t *testing.T) {
	s := marineSponsorsScene(t, 1, 2, true)
	s.Players[0].X, s.Players[0].Reputation = 1, 3
	s.Display = []string{"201", "205", "223"}
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors"})
	rejectUnchanged(t, s, Command{Kind: "choice", Cards: []string{"223"}})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "xToReputation"})
	if s.Players[0].Reputation != 4 || s.Players[0].X != 0 || s.Resolution.Power != 2 {
		t.Fatal("pre-exchange affected locked strength")
	}
	s = restoreAssociationState(t, s)
	rejectUnchanged(t, s, Command{Kind: "choice", Choice: "moneyToX"})
	s = applyOK(t, s, Command{Kind: "choice", Cards: []string{"223"}})
	if s.Players[0].Money != 17 || s.Turn != 1 {
		t.Fatal("pre reputation did not enable third slot")
	}
}

func TestMarineSponsorsOneBeforeMoneyCannotBorrowAndPostUsesMainIncome(t *testing.T) {
	s := marineSponsorsScene(t, 1, 4, true)
	s.Players[0].Money, s.Players[0].X = 0, 1
	s.Display = []string{"208"}
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors"})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "xToMoney"})
	s = applyOK(t, s, Command{Kind: "choice", Cards: []string{"208"}})
	s = sponsorPick(t, s, "208", "gain")
	s = sponsorPick(t, s, "208", "gain")
	s = finishSponsor(t, s)
	if s.Players[0].Money != 6 || s.Players[0].X != 0 || s.Turn != 1 {
		t.Fatal("pre money not available for public price")
	}
	s = marineSponsorsScene(t, 1, 5, false)
	s.Players[0].Money, s.Players[0].X = 0, 0
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors", Mode: "money"})
	rejectUnchanged(t, s, Command{Kind: "choice", Choice: "moneyToX"})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "skip"})
	if s.Players[0].Money != 5 || s.Resolution.SponsorWindow != "after" || s.Players[0].Actions[4].Kind != "sponsors" {
		t.Fatal("post window must precede slide")
	}
	s = restoreAssociationState(t, s)
	s = applyOK(t, s, Command{Kind: "choice", Choice: "moneyToX"})
	if s.Players[0].Money != 0 || s.Players[0].X != 1 || s.Break != 5 || s.Turn != 1 {
		t.Fatal("post income exchange")
	}
}

func TestMarineSponsorsOneEachRepeatMayExchangeAndNewXOnlyBoostsNext(t *testing.T) {
	s := marineSponsorsScene(t, 1, 2, true)
	s.Players[0].Money, s.Players[0].X = 10, 0
	s.Players[0].Multipliers = map[string]int{"sponsors": 1}
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors", Mode: "money"})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "skip"})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "moneyToX"})
	if s.Players[0].Money != 9 || s.Players[0].X != 1 || s.Resolution.Input.Kind != "repeatAction" {
		t.Fatal("first post exchange")
	}
	s = applyOK(t, s, Command{Kind: "choice", Mode: "money", Boost: 1})
	if s.Resolution.Power != 3 || s.Players[0].X != 0 {
		t.Fatal("second strength")
	}
	s = applyOK(t, s, Command{Kind: "choice", Choice: "skip"})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "moneyToReputation"})
	if s.Players[0].Money != 10 || s.Players[0].Reputation != 1 || s.Break != 5 || s.Turn != 1 {
		t.Fatal("second exchange not reset")
	}
}

func TestMarineSponsorsOneRepInterruptAndLockedFace(t *testing.T) {
	s := marineSponsorsScene(t, 1, 2, true, "223")
	s.Players[0].Reputation, s.Players[0].X = 4, 1
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors"})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "xToReputation"})
	if s.Pending[0].Kind != "upgrade" {
		t.Fatal("rep5 upgrade did not interrupt")
	}
	rejectUnchanged(t, s, Command{Kind: "choice", Cards: []string{"223"}})
	s = restoreAssociationState(t, s)
	s = applyOK(t, s, Command{Kind: "choice", Choice: "upgrade", Target: "cards"})
	s = applyOK(t, s, Command{Kind: "choice", Cards: []string{"223"}})
	if s.Turn != 1 {
		t.Fatal("did not resume main after upgrade")
	}
	s = marineSponsorsScene(t, 1, 5, false)
	s.Players[0].X = 1
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors", Mode: "money"})
	s.Players[0].Actions[4].Upgraded = true
	rejectUnchanged(t, s, Command{Kind: "choice", Choice: "xToReputation"})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "skip"})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "skip"})
	if s.Players[0].Money != 25 || s.Turn != 1 {
		t.Fatal("skipping both windows or locked money face")
	}
}
