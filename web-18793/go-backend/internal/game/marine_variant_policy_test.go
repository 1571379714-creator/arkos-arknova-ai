package game

import (
	"reflect"
	"testing"
)

// These fixtures exercise separate action windows through Apply. They document
// the explicitly provisional v27 policy, not a complete game or official ruling.
func TestVariantPolicyAnimalsThreePerAnimalPayment(t *testing.T) {
	for _, pay := range []bool{false, true} {
		t.Run(map[bool]string{false: "AN3_PAY_DECLINE", true: "AN3_PAY_EACH"}[pay], func(t *testing.T) {
			s := marineAnimalsScene(t, 3, 3, true, "486", "488")
			s = applyOK(t, s, Command{Kind: "action", Action: "animals", Cards: []string{"486"}, Enclosures: []int{1}, AnimalExtraPayment: pay})
			s = resolveGains(t, restoreAssociationState(t, s))
			s = applyOK(t, s, Command{Kind: "choice", Cards: []string{"488"}, Enclosures: []int{2}, AnimalExtraPayment: pay})
			s = resolveGains(t, s)
			wantMoney, wantAppeal := 12, 4
			if pay {
				wantMoney, wantAppeal = 8, 6
			}
			if s.Turn != 1 || s.Players[0].Money != wantMoney || s.Players[0].Appeal != wantAppeal || s.Resolution != nil {
				t.Fatal("per-animal payment/appeal or II discount", s.Players[0], s.Resolution)
			}
		})
	}
	t.Run("AN3_NO_FUTURE_MONEY", func(t *testing.T) {
		s := marineAnimalsScene(t, 3, 2, true, "486")
		s.Players[0].Money = 4
		s.Players[0].Played = []string{"237"} // Its new reptile icon will earn 3 money.
		rejectUnchanged(t, s, Command{Kind: "action", Action: "animals", Cards: []string{"486"}, Enclosures: []int{1}, AnimalExtraPayment: true})
		s = applyOK(t, s, Command{Kind: "action", Action: "animals", Cards: []string{"486"}, Enclosures: []int{1}})
		s = sponsorPick(t, s, "237", "gain")
		s = resolveGains(t, s)
		if s.Players[0].Money != 3 || s.Players[0].Appeal != 2 {
			t.Fatal("declining unfunded payment did not retain ordinary animal")
		}
	})
	t.Run("AN3_REPEAT_RESET", func(t *testing.T) {
		s := marineAnimalsScene(t, 3, 2, true, "486", "488")
		s.Players[0].Multipliers = map[string]int{"animals": 1}
		s = resolveGains(t, applyOK(t, s, Command{Kind: "action", Action: "animals", Cards: []string{"486"}, Enclosures: []int{1}, AnimalExtraPayment: true}))
		if s.Resolution.Input.Kind != "repeatAction" || s.Players[0].Actions[1].Kind != "animals" {
			t.Fatal("slid before repeat")
		}
		s = restoreAssociationState(t, s)
		s = applyOK(t, s, Command{Kind: "choice", Cards: []string{"488"}, Enclosures: []int{2}})
		s = resolveGains(t, s)
		if s.Players[0].Money != 10 || s.Players[0].Appeal != 5 || s.Turn != 1 {
			t.Fatal("first extra payment carried into the repeat")
		}
	})
	for _, up := range []bool{false, true} {
		s := marineAnimalsScene(t, 3, 2, up, "486")
		if !up {
			rejectUnchanged(t, s, Command{Kind: "action", Action: "animals", Cards: []string{"486"}, Enclosures: []int{1}, AnimalExtraPayment: true})
		}
		s = applyOK(t, s, Command{Kind: "action", Action: "animals", Mode: "x", AnimalExtraPayment: true})
		if s.Players[0].Money != 20 || s.Players[0].Appeal != 0 || s.Players[0].X != 1 {
			t.Fatal("AN3_X_NO_PAYMENT")
		}
	}
}

func TestVariantPolicyAnimalsOneIndependentWaivers(t *testing.T) {
	t.Run("AN1_TILE_STACK", func(t *testing.T) {
		s := marineAnimalsScene(t, 1, 5, false, "402")
		s.Players[0].BonusTiles = []string{"ignore_animal_requirements_3"}
		s = applyOK(t, s, Command{Kind: "action", Action: "animals", Cards: []string{"402"}, Enclosures: []int{1}, AnimalWaiver: true, AnimalWaiverRequirement: "predator", UseBonus: "ignore_animal_requirements_3"})
		if s.Players[0].Money != 4 || s.Players[0].hasBonus("ignore_animal_requirements_3") || s.Resolution.Remaining != 0 {
			t.Fatal("stacked tile not consumed exactly once")
		}
	})
	t.Run("AN1_CAMOUFLAGE_DISTINCT", func(t *testing.T) {
		s := marineAnimalsScene(t, 1, 5, false, "492") // Australia + science.
		s.Players[0].Camouflages = []string{"548"}
		s = applyOK(t, s, Command{Kind: "action", Action: "animals", Cards: []string{"492"}, Enclosures: []int{1}, AnimalWaiver: true, AnimalWaiverRequirement: "australia", Camouflage: "548", IgnoreRequirement: "science"})
		if len(s.Players[0].Camouflages) != 0 || s.Players[0].Money != 10 {
			t.Fatal("separate selections overwrote one another")
		}
	})
	t.Run("AN1_REPEATED_ICON_UNITS", func(t *testing.T) {
		s := marineAnimalsScene(t, 1, 5, false, "402") // Three predator units.
		s.Players[0].Camouflages = []string{"548"}
		c := Command{Kind: "action", Action: "animals", Cards: []string{"402"}, Enclosures: []int{1}, AnimalWaiver: true, AnimalWaiverRequirement: "predator", Camouflage: "548", IgnoreRequirement: "predator"}
		rejectUnchanged(t, s, c)              // Two sources cannot remove all three units.
		s.Players[0].Played = []string{"405"} // One existing predator supplies the last.
		s = applyOK(t, s, c)
		if s.Players[0].Money != 4 || len(s.Players[0].Camouflages) != 0 {
			t.Fatal("repeated-unit accounting")
		}
	})
	t.Run("AN1_BAD_STACK_ATOMIC", func(t *testing.T) {
		s := marineAnimalsScene(t, 1, 5, false, "420")
		s.Players[0].Camouflages = []string{"548"}
		s.Players[0].BonusTiles = []string{"ignore_animal_requirements_3"}
		// Europe has only one printed unit; the two explicit sources cannot
		// target that same unit even when a tile would cover other deficits.
		rejectUnchanged(t, s, Command{Kind: "action", Action: "animals", Cards: []string{"420"}, Enclosures: []int{1}, AnimalWaiver: true, AnimalWaiverRequirement: "europe", Camouflage: "548", IgnoreRequirement: "europe", UseBonus: "ignore_animal_requirements_3"})
		rejectUnchanged(t, s, Command{Kind: "action", Action: "animals", Cards: []string{"420"}, Enclosures: []int{999}, AnimalWaiver: true, AnimalWaiverRequirement: "europe", UseBonus: "ignore_animal_requirements_3"})
	})
	t.Run("AN1_RESEARCH_STACK", func(t *testing.T) {
		s := marineAnimalsScene(t, 1, 5, false, "402")
		p := &s.Players[0]
		p.MapID = "6"
		p.Played = []string{"263"} // One continuous large-animal waiver.
		for i, cell := range specialFor(p).Activation {
			p.Enclosures = append(p.Enclosures, Enclosure{ID: 100 + i, Kind: "pavilion", Cells: []Hex{{cell[0], cell[1]}}})
		}
		if specialFor(p).ID != "research_institute" {
			t.Fatal("wrong research fixture")
		}
		s = applyOK(t, s, Command{Kind: "action", Action: "animals", Cards: []string{"402"}, Enclosures: []int{1}, AnimalWaiver: true, AnimalWaiverRequirement: "predator"})
		if !contains(s.Players[0].Played, "402") || s.Players[0].Money != 4 {
			t.Fatal("three independent waiver units did not combine")
		}
	})
}

func TestVariantPolicyAnimalsOneWazaExtraDoesNotInheritWaiver(t *testing.T) {
	s := marineAnimalsScene(t, 1, 5, false, "420", "452")
	s.Players[0].Played = []string{"228"}
	s.Players[0].Money = 40
	s.Deck = []string{"201"}
	s = applyOK(t, s, Command{Kind: "action", Action: "animals", Cards: []string{"420"}, Enclosures: []int{1}, AnimalWaiver: true, AnimalWaiverRequirement: "europe"})
	s = chooseEffect(t, s, "hunter")
	s = resolveGains(t, s)
	if s.Resolution.Input.Kind != "wazaSmallAnimal" {
		t.Fatal("AN1_WAZA_EXTRA_NO_INHERIT: main waiver blocked independent extension")
	}
	s = restoreAssociationState(t, s)
	rejectUnchanged(t, s, Command{Kind: "choice", Cards: []string{"452"}, Enclosures: []int{2}})
	rejectUnchanged(t, s, Command{Kind: "choice", Cards: []string{"452"}, Enclosures: []int{2}, AnimalWaiver: true, AnimalWaiverRequirement: "africa"})
	s.Players[0].BonusTiles = []string{"ignore_animal_requirements_3"}
	s = resolveGains(t, applyOK(t, s, Command{Kind: "choice", Cards: []string{"452"}, Enclosures: []int{2}, UseBonus: "ignore_animal_requirements_3"}))
	if s.Resolution != nil && s.Resolution.Input != nil && s.Resolution.Input.Kind == "wazaSmallAnimal" {
		t.Fatal("extra play recursively granted extension")
	}
}

func TestVariantPolicyAnimalsTwoRepeatHuntsAfterSlide(t *testing.T) {
	for _, firstHit := range []bool{false, true} {
		t.Run(map[bool]string{false: "AN2_FIRST_MISS_ALLOWS_NEXT", true: "AN2_FIRST_HIT_BLOCKS_NEXT"}[firstHit], func(t *testing.T) {
			s := marineAnimalsScene(t, 2, 2, false, "486", "488")
			s.Players[0].Multipliers = map[string]int{"animals": 1}
			s.Deck = []string{"201", "223", "247", "208", "417", "209", "205", "202"}
			if firstHit {
				s.Deck[0], s.Deck[4] = s.Deck[4], s.Deck[0]
			}
			s = resolveGains(t, applyOK(t, s, Command{Kind: "action", Action: "animals", Cards: []string{"486"}, Enclosures: []int{1}}))
			if s.Resolution.Input.Kind != "repeatAction" || s.Players[0].Actions[1].Kind != "animals" || len(s.Revealed) != 0 {
				t.Fatal("AN2_REPEAT_NO_INTERIM_HUNT")
			}
			s = resolveGains(t, applyOK(t, restoreAssociationState(t, s), Command{Kind: "choice", Cards: []string{"488"}, Enclosures: []int{2}}))
			if s.Players[0].Actions[0].Kind != "animals" || len(s.Resolution.Groups[0]) != 2 {
				t.Fatal("two completed executions did not defer two hunts")
			}
			s = chooseEffect(t, s, "marine_hunter")
			s = applyOK(t, s, Command{Kind: "choice", Choice: "reveal"})
			if firstHit {
				s = applyOK(t, s, Command{Kind: "choice", Cards: []string{"417"}})
			}
			s = chooseEffect(t, restoreAssociationState(t, s), "marine_hunter")
			if !firstHit {
				s = applyOK(t, s, Command{Kind: "choice", Choice: "reveal"})
				s = applyOK(t, s, Command{Kind: "choice", Cards: []string{"417"}})
			}
			wantDiscard := 7
			if firstHit {
				wantDiscard = 3
			}
			if s.Turn != 1 || !reflect.DeepEqual(s.Players[0].Hand, []string{"417"}) || len(s.Discard) != wantDiscard {
				t.Fatal("hunt eligibility was cached at action start", s.Discard, s.Resolution)
			}
		})
	}
	t.Run("AN2_FINISH_REPEAT_ONE_OFFER", func(t *testing.T) {
		s := marineAnimalsScene(t, 2, 2, false, "486")
		s.Players[0].Multipliers = map[string]int{"animals": 1}
		s = resolveGains(t, applyOK(t, s, Command{Kind: "action", Action: "animals", Cards: []string{"486"}, Enclosures: []int{1}}))
		s = applyOK(t, s, Command{Kind: "choice", Choice: "finish"})
		if len(s.Resolution.Groups[0]) != 1 {
			t.Fatal("unexecuted repeat granted hunter")
		}
		s = chooseEffect(t, s, "marine_hunter")
		s = applyOK(t, s, Command{Kind: "choice", Choice: "skip"})
		if s.Turn != 1 || s.Players[0].Multipliers["animals"] != 1 {
			t.Fatal("skipped repeat consumed marker")
		}
	})
}

func TestVariantPolicyAssociationTwoZeroFloor(t *testing.T) {
	s := associationTwoScene(t, 2, true)
	s = applyOK(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "reputation", ExtraWorkers: 2}}})
	if s.Resolution.Remaining != 2 || s.Players[0].Available != 1 || workersOnTask(&s.Players[0], "reputation") != 3 {
		t.Fatal("AS2_ZERO_FLOOR / AS2_ALL_WORKERS_COMMIT")
	}
	s = restoreAssociationState(t, s)
	rejectUnchanged(t, s, Command{Kind: "choice", Tasks: []Task{{Kind: "partner", Target: "africa"}}})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "finish"})
	if s.Turn != 1 || s.Players[0].Reputation != 2 {
		t.Fatal("AS2_NO_NEGATIVE_BUDGET")
	}
}

func TestVariantPolicyAssociationThreeProjectSurplusOrder(t *testing.T) {
	for _, firstX := range []bool{false, true} {
		s := supportScene(t)
		s.Ruleset = "marine"
		setAction(&s.Players[0], "association", 4, false)
		s.Players[0].Actions[3].Variant = 3
		s.Players[0].Played = append(s.Players[0].Played, "203")
		s.Players[0].X = 1
		s = applyOK(t, s, Command{Kind: "action", Action: "association", Boost: 1, Tasks: []Task{{Kind: "project", Target: "110", Tier: 2}}})
		if firstX {
			s = chooseEffect(t, s, "gain") // Outer group's gain is Association 3 X.
		}
		s = chooseEffect(t, s, "group")
		s = chooseEffect(t, s, "gain")
		s = applyOK(t, s, Command{Kind: "choice", Choice: "upgrade", Target: "association"})
		s = chooseEffect(t, s, "project_cube")
		s = applyOK(t, s, Command{Kind: "choice", Choice: "income_money_5"})
		if !firstX {
			s = resolveGains(t, restoreAssociationState(t, s))
		}
		if s.Turn != 1 || s.Players[0].X != 1 || !s.Players[0].Actions[0].Upgraded {
			t.Fatal("AS3_PROJECT_X_ORDER / AS3_LOCKED_FACE", firstX, s.Players[0], s.Resolution)
		}
	}
}

func TestVariantPolicyAssociationThreeNestedDonationRepricesTerminal(t *testing.T) {
	s := associationThreeScene(t, 5, true)
	s.Players[0].X = 2
	s = applyOK(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "reputation"}}})
	// Controlled reward source window; its continuation is the actual action.
	s.Pending = nil
	s.input("sponsorDonation", "273", 1, nil)
	s = applyOK(t, restoreAssociationState(t, s), Command{Kind: "choice", Choice: "donate"})
	if s.Players[0].Money != 18 || len(s.Donations) != 1 || s.Project(0).Players[0].DonationCost != 3 {
		t.Fatal("AS3_SPONSOR_DONATION_SEPARATE")
	}
	s = applyOK(t, s, Command{Kind: "choice", Choice: "donate"})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "upgrade", Target: "cards"})
	if s.Turn != 1 || s.Players[0].Money != 15 || s.Players[0].X != 2 || len(s.Donations) != 2 {
		t.Fatal("AS3_TERMINAL_REPRICE")
	}
}

func TestVariantPolicyAssociationFourRepeatDeterminations(t *testing.T) {
	for _, mixed := range []bool{false, true} {
		s := associationFourScene(t, 5, false)
		s.Players[0].Multipliers = map[string]int{"association": 1}
		s = applyOK(t, s, Command{Kind: "action", Action: "association", Mode: "determination"})
		if s.Resolution.Input.Kind != "repeatAction" || s.Players[0].Actions[4].Kind != "association" {
			t.Fatal("AS4_DEFER_UNTIL_SLIDE")
		}
		second := Command{Kind: "choice", Mode: "determination"}
		if mixed {
			second = Command{Kind: "choice", Tasks: []Task{{Kind: "reputation"}}}
		}
		s = applyOK(t, restoreAssociationState(t, s), second)
		count := 2
		if mixed {
			count = 1
		}
		if s.Players[0].Actions[0].Kind != "association" || len(s.Resolution.Groups[0]) != count {
			t.Fatal("aggregate slide or determination count")
		}
		money := s.Players[0].Money
		for i := 0; i < count; i++ {
			s = chooseEffect(t, s, "determination")
			strength, _ := action(&s.Players[0], "sponsors")
			s = applyOK(t, restoreAssociationState(t, s), Command{Kind: "choice", Action: "sponsors", Mode: "money"})
			money += strength
		}
		if s.Turn != 1 || s.Players[0].Money != money || s.Players[0].Available != map[bool]int{false: 4, true: 3}[mixed] {
			t.Fatal("AS4_REPEAT_TWO_DETERMINATIONS / AS4_REPEAT_MIXED", s.Resolution)
		}
	}
}

func TestVariantPolicySponsorsThreeClampAndAtomicCoupon(t *testing.T) {
	s := marineSponsorsScene(t, 3, 1, true, "405", "223", "230")
	coverHollywood(s, "8")
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors"})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "discount", Discard: []string{"405"}})
	rejectUnchanged(t, s, Command{Kind: "choice", Cards: []string{"201"}, SponsorDiscount: true})
	rejectUnchanged(t, s, Command{Kind: "choice", Cards: []string{"223"}, SponsorDiscount: true, Cells: []Hex{{99, 99}}})
	if !s.Resolution.SponsorDiscountAvailable {
		t.Fatal("SP3_COUPON_ATOMIC")
	}
	s = resolveGains(t, applyOK(t, restoreAssociationState(t, s), Command{Kind: "choice", Cards: []string{"223"}, SponsorDiscount: true}))
	if s.Resolution.Remaining != 2 || s.Resolution.SponsorDiscountAvailable || !contains(s.Players[0].Played, "223") {
		t.Fatal("SP3_ZERO_LEVEL_COUPON / SP3_HOLLYWOOD_ZERO")
	}
	// The zero-level card cannot finance level 3 after the coupon is spent.
	rejectUnchanged(t, s, Command{Kind: "choice", Cards: []string{"230"}})
}

func TestVariantPolicyWazaMidActionAcquisition(t *testing.T) {
	for _, small := range []bool{false, true} {
		animal := "417"
		if small {
			animal = "486"
		}
		s := marineAnimalsScene(t, 0, 2, false, animal, "228")
		s.Players[0].Reputation = 3
		s = applyOK(t, s, Command{Kind: "action", Action: "animals", Cards: []string{animal}, Enclosures: []int{1}})
		// Marketing is a supported paid-sponsor reward window. Install that
		// source before this actual admission's immediate gains finish.
		s.Pending = nil
		s.input("marketing", "550", 1, nil)
		s = applyOK(t, restoreAssociationState(t, s), Command{Kind: "choice", Cards: []string{"228"}})
		s = sponsorPick(t, s, "228", "gain")
		s = resolveGains(t, s)
		if !small {
			s = chooseEffect(t, s, "pack")
		}
		if small {
			if s.Resolution.Input.Kind != "wazaSmallAnimal" || s.Players[0].Money != 13 || s.Players[0].Actions[1].Kind != "animals" {
				t.Fatal("WAZA_MID_ACTION_ACTIVATION", s.Resolution, s.Players[0])
			}
			s = applyOK(t, s, Command{Kind: "choice", Choice: "skip"})
			if s.Resolution != nil && s.Resolution.Input != nil && s.Resolution.Input.Kind == "wazaSmallDisplay" {
				s = applyOK(t, s, Command{Kind: "choice", Choice: "skip"})
			}
		} else if s.Resolution != nil && s.Resolution.Input != nil && s.Resolution.Input.Kind == "wazaSmallAnimal" {
			t.Fatal("WAZA_MID_ACTION_LARGE_NO_EXTRA")
		}
		if s.Resolution != nil || s.Turn != 1 {
			t.Fatal("mid-action sponsor acquisition did not finish the interrupted action", s.Resolution)
		}
	}
}

func TestVariantPolicyAssociationOneUniversityNoHitCompletes(t *testing.T) {
	for _, empty := range []bool{false, true} {
		s := associationOneScene(t, true)
		s.Deck = []string{"201", "223", "417"}
		if empty {
			s.Deck = nil
		}
		s.Discard = []string{"236"} // Matching primate exists only in discard.
		deck := append([]string{}, s.Deck...)
		s = applyOK(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "university", Target: "animal:primate"}}})
		s = chooseEffect(t, s, "university_search")
		s = applyOK(t, restoreAssociationState(t, s), Command{Kind: "choice", Choice: "search"})
		if !reflect.DeepEqual(append([]string{}, s.Deck...), deck) || !reflect.DeepEqual(s.Discard, []string{"236"}) || len(s.Players[0].Hand) != 0 || !contains(s.Players[0].Universities, "animal:primate") {
			t.Fatal("UNI_NO_HIT_ONE_PASS / UNI_EMPTY_NO_RECYCLE")
		}
		s = applyOK(t, s, Command{Kind: "choice", Choice: "finish"})
		if s.Turn != 1 {
			t.Fatal("optional no-hit search blocked completion")
		}
	}
}
