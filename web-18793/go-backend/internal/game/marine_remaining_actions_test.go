package game

import "testing"

func TestSponsorsThreeMoneyWindowsFacesAndDiscardFilters(t *testing.T) {
	for _, up := range []bool{false, true} {
		for _, after := range []bool{false, true} {
			s := marineSponsorsScene(t, 3, 2, up, "223", "405")
			s = applyOK(t, s, Command{Kind: "action", Action: "sponsors", Mode: "money"})
			if s.Players[0].Money != 20 || s.Break != 0 {
				t.Fatal("main ran before exchange decision")
			}
			if after {
				s = applyOK(t, s, Command{Kind: "choice", Choice: "skip"})
			}
			rejectUnchanged(t, s, Command{Kind: "choice", Choice: "discount", Discard: []string{"223"}})
			id := "223"
			if up {
				id = "405"
			} else {
				rejectUnchanged(t, s, Command{Kind: "choice", Choice: "money", Discard: []string{"405"}})
			}
			s = restoreAssociationState(t, s)
			s = applyOK(t, s, Command{Kind: "choice", Choice: "money", Discard: []string{id}})
			want := 26
			if up {
				want = 28
			}
			if s.Players[0].Money != want || s.Break != 2 || s.Turn != 1 || !contains(s.Discard, id) {
				t.Fatal("exchange/income/slide incorrect", up, after)
			}
		}
	}
}

func TestSponsorsThreeCouponCanWaitForSecondCardButCannotBeBoughtMidAction(t *testing.T) {
	s := marineSponsorsScene(t, 3, 3, true, "405", "223", "225")
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors"})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "discount", Discard: []string{"405"}})
	s = applyOK(t, s, Command{Kind: "choice", Cards: []string{"223"}})
	s = resolveGains(t, s)
	if s.Resolution.Remaining != 1 || !s.Resolution.SponsorDiscountAvailable {
		t.Fatal("coupon automatically spent on first sponsor")
	}
	rejectUnchanged(t, s, Command{Kind: "choice", Cards: []string{"225"}})
	s = restoreAssociationState(t, s)
	s = applyOK(t, s, Command{Kind: "choice", Cards: []string{"225"}, SponsorDiscount: true})
	if s.Resolution.Remaining != 0 || s.Resolution.SponsorDiscountAvailable || !contains(s.Players[0].Played, "225") {
		t.Fatal("one-card discount not applied exactly once")
	}
	s = marineSponsorsScene(t, 3, 5, true, "223", "405")
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors"})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "skip"})
	s = resolveGains(t, applyOK(t, s, Command{Kind: "choice", Cards: []string{"223"}}))
	rejectUnchanged(t, s, Command{Kind: "choice", Choice: "discount", Discard: []string{"405"}})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "finish"})
	rejectUnchanged(t, s, Command{Kind: "choice", Choice: "discount", Discard: []string{"405"}})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "money", Discard: []string{"405"}})
	if s.Players[0].Money != 24 || s.Turn != 1 {
		t.Fatal("after window did not retain cash option")
	}
}

func TestSponsorsThreeCouponKeepsRequirementsFolderCostAndZeroBudgetChoice(t *testing.T) {
	s := marineSponsorsScene(t, 3, 1, true, "405")
	s.Display = []string{"223", "201", "202", "203", "204", "205"}
	s.Players[0].Money = 0
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors"})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "discount", Discard: []string{"405"}})
	rejectUnchanged(t, s, Command{Kind: "choice", Cards: []string{"223"}, SponsorDiscount: true})
	s.Players[0].Money = 1
	s = resolveGains(t, applyOK(t, s, Command{Kind: "choice", Cards: []string{"223"}, SponsorDiscount: true}))
	if s.Players[0].Money != 0 || s.Display[0] != "" || s.Resolution.Remaining != 1 {
		t.Fatal("discount changed folder fee or refilled early")
	}
	s = marineSponsorsScene(t, 3, 1, true, "405", "201")
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors"})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "discount", Discard: []string{"405"}})
	rejectUnchanged(t, s, Command{Kind: "choice", Cards: []string{"201"}, SponsorDiscount: true})
	s = marineSponsorsScene(t, 3, 1, true, "405", "223")
	coverHollywood(s, "8")
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors"})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "discount", Discard: []string{"405"}})
	s.Resolution.Remaining = 0 // Exhausted budget must still offer the level-zero admission.
	if err := s.resumeResolution(); err != nil {
		t.Fatal(err)
	}
	s = resolveGains(t, applyOK(t, s, Command{Kind: "choice", Cards: []string{"223"}, SponsorDiscount: true}))
	if !contains(s.Players[0].Played, "223") {
		t.Fatal("zero-level admission refused")
	}
}

func TestSponsorsThreeRepeatRestoresExchangeAndXNeverRunsIt(t *testing.T) {
	s := marineSponsorsScene(t, 3, 2, false, "223", "225")
	s.Players[0].Multipliers = map[string]int{"sponsors": 1}
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors", Mode: "money"})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "money", Discard: []string{"223"}})
	if s.Resolution.Input.Kind != "repeatAction" {
		t.Fatal("not at repeat boundary")
	}
	s = applyOK(t, s, Command{Kind: "choice", Mode: "money"})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "money", Discard: []string{"225"}})
	if s.Players[0].Money != 32 || s.Break != 4 || s.Turn != 1 {
		t.Fatal("exchange allowance did not renew per execution")
	}
	s = marineSponsorsScene(t, 3, 5, true, "405")
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors", Mode: "x"})
	if s.Resolution != nil || s.Players[0].Money != 20 || len(s.Players[0].Hand) != 1 {
		t.Fatal("taking X executed exchange")
	}
}

func associationTwoScene(t *testing.T, power int, up bool) *State {
	s := associationFourScene(t, power, up)
	s.Players[0].Actions[power-1].Variant = 2
	return s
}

func TestSponsorsThreeCouponDoesNotPayForNestedMarketing(t *testing.T) {
	s := marineSponsorsScene(t, 3, 3, true, "405", "223")
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors"})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "discount", Discard: []string{"405"}})
	s.Pending = nil
	if err := s.executeEffect(RuntimeEffect{Source: "marketing", Op: "marketing"}); err != nil {
		t.Fatal(err)
	}
	rejectUnchanged(t, s, Command{Kind: "choice", Cards: []string{"223"}, SponsorDiscount: true})
	s = applyOK(t, s, Command{Kind: "choice", Cards: []string{"223"}})
	s = resolveGains(t, s)
	if s.Players[0].Money != 17 || s.Resolution.Remaining != 4 || !s.Resolution.SponsorDiscountAvailable {
		t.Fatal("nested paid sponsor spent outer budget or coupon")
	}
}

func TestAssociationTwoWorkersReturnAtBreak(t *testing.T) {
	for _, up := range []bool{false, true} {
		s := associationTwoScene(t, 5, up)
		if up {
			s = applyOK(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "university", Target: "science", ExtraWorkers: 2}}})
			s = applyOK(t, s, Command{Kind: "choice", Choice: "finish"})
		} else {
			s.Players[0].Workers = 2
			s.Players[0].Available = 2
			s = applyOK(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "hire"}}})
		}
		if err := s.doBreak(); err != nil {
			t.Fatal(err)
		}
		if s.Players[0].Available != s.Players[0].Workers || len(s.Players[0].AssociationWorkers) != 0 || workerCost(&s.Players[0], "project") != 1 {
			t.Fatal("break left hired or extra workers on board")
		}
	}
}

func TestAssociationTwoHirePlacesNewWorkerOnTaskAndAwardsLastWorker(t *testing.T) {
	for _, workers := range []int{1, 3} {
		s := associationTwoScene(t, 5, false)
		s.Players[0].Workers, s.Players[0].Available = workers, workers
		s.Players[0].Hand = nil
		s.Players[0].Played = nil
		s.Projects = nil
		s = applyOK(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "hire"}}})
		s = resolveGains(t, s)
		if s.Players[0].Workers != workers+1 || s.Players[0].Available != workers-1 || workersOnTask(&s.Players[0], "project") != 2 || len(s.Players[0].Claimed) != 0 {
			t.Fatal("hire supported a project or made hired worker immediately available")
		}
		if workers == 3 && s.Players[0].Conservation != 2 {
			t.Fatal("last worker map bonus missing")
		}
		if err := returnWorker(&s.Players[0], "project"); err != nil {
			t.Fatal(err)
		}
		if workersOnTask(&s.Players[0], "project") != 1 || workerCost(&s.Players[0], "project") != 2 {
			t.Fatal("extra shift did not preserve actual occupation")
		}
	}
	s := associationTwoScene(t, 4, false)
	s.Players[0].Workers, s.Players[0].Available = 2, 2
	rejectUnchanged(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "hire"}}})
	s.Players[0].Played = []string{"203"}
	s = applyOK(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "hire"}}})
	if s.Players[0].Workers != 3 {
		t.Fatal("actual project task strength modifier ignored")
	}
	for _, up := range []bool{false, true} {
		s = associationTwoScene(t, 5, up)
		rejectUnchanged(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "hire"}}})
	}
}

func TestAssociationTwoExtraWorkersReduceOnlyChosenTaskAndRespectOccupancy(t *testing.T) {
	s := associationTwoScene(t, 3, true)
	s = applyOK(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "university", Target: "science", ExtraWorkers: 1}}})
	if s.Resolution.Remaining != 1 || s.Players[0].Available != 2 || workersOnTask(&s.Players[0], "university") != 2 {
		t.Fatal("university task reduction or worker positions incorrect")
	}
	s = restoreAssociationState(t, s)
	s = applyOK(t, s, Command{Kind: "choice", Tasks: []Task{{Kind: "partner", Target: "africa", ExtraWorkers: 1}}})
	if s.Resolution.Remaining != 0 || s.Players[0].Available != 0 || workersOnTask(&s.Players[0], "partner") != 2 {
		t.Fatal("second task borrowed previous discount")
	}
	rejectUnchanged(t, s, Command{Kind: "choice", Tasks: []Task{{Kind: "reputation", ExtraWorkers: 1}}})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "finish"})
	if s.Turn != 1 {
		t.Fatal("action not complete")
	}
	s = associationTwoScene(t, 1, true)
	s = applyOK(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "reputation", ExtraWorkers: 1}}})
	if s.Resolution.Remaining != 1 || s.Players[0].Reputation != 2 {
		t.Fatal("zero cost task should not create strength")
	}
	rejectUnchanged(t, s, Command{Kind: "choice", Tasks: []Task{{Kind: "reputation", ExtraWorkers: 1}}})
	s = associationTwoScene(t, 5, true)
	s = applyOK(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "reputation", ExtraWorkers: 2}}})
	if s.Resolution.Remaining != 5 || s.Players[0].Available != 1 {
		t.Fatal("over-discounted task must cost zero and commit all workers")
	}
	s.Players[0].Available = 1
	rejectUnchanged(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "partner", Target: "africa", ExtraWorkers: 1}}})
	s = associationTwoScene(t, 5, false)
	rejectUnchanged(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "university", Target: "science", ExtraWorkers: 1}}})
}

func TestAssociationTwoExtraWorkersCanShareTaskAndAddToRepeatRequirement(t *testing.T) {
	s := associationTwoScene(t, 1, true)
	s = applyOK(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "university", Target: "science", ExtraWorkers: 2}}})
	if s.Players[0].Available != 1 || workersOnTask(&s.Players[0], "university") != 3 || s.Resolution.Remaining != 1 {
		t.Fatal("two extras on same task failed")
	}
	s = associationTwoScene(t, 1, true)
	s.Players[0].Available = 3
	s.Players[0].AssociationWorkers = map[string]int{"partner": 1}
	s = applyOK(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "partner", Target: "africa", ExtraWorkers: 1}}})
	if s.Players[0].Available != 0 || workersOnTask(&s.Players[0], "partner") != 4 {
		t.Fatal("extra worker replaced required repeat workers")
	}
	s = supportScene(t)
	s.Ruleset = "marine"
	setAction(&s.Players[0], "association", 3, true)
	s.Players[0].Actions[2].Variant = 2
	s.Players[0].Workers, s.Players[0].Available = 2, 2
	s = applyOK(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "project", Target: "110", Tier: 2, ExtraWorkers: 1}}})
	if s.Resolution.Remaining != 0 || s.Players[0].Available != 0 || workersOnTask(&s.Players[0], "project") != 2 || len(s.Players[0].Claimed) != 1 {
		t.Fatal("project path ignored extra workers")
	}
}

func TestAssociationTwoLaterActionCountsPreviouslyDeployedExtraWorker(t *testing.T) {
	// BGA #149714: one earlier task with an extra worker already occupies
	// two spaces. A new action and two idle workers do not reopen that task.
	for _, deployed := range []int{1, 2} {
		s := associationTwoScene(t, 5, true)
		p := &s.Players[0]
		p.Workers, p.Available = deployed+2, 2
		p.Reputation = 2
		p.Used = map[string]int{"reputation": 1}
		p.AssociationWorkers = map[string]int{"reputation": deployed}
		command := Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "reputation"}}}
		if deployed == 2 {
			rejectUnchanged(t, s, command)
			continue
		}
		// Control: with only one worker on that task, the two idle workers
		// can perform it again in this otherwise identical situation.
		s = applyOK(t, s, command)
		if s.Players[0].Available != 0 || s.Players[0].Reputation != 4 || s.Players[0].AssociationWorkers["reputation"] != 3 {
			t.Fatal("a task with only one deployed worker should remain repeatable with two idle workers")
		}
	}
}
