package game

import "testing"

func extraBuildScene(t *testing.T, variant int, up bool) *State {
	s := marineBuildScene(t, variant, 1, up)
	if variant == 2 {
		s.Players[0].Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: []Hex{{0, 3}}}, {ID: 2, Kind: "enclosure", Cells: []Hex{{1, 2}}}, {ID: 3, Kind: "enclosure", Cells: []Hex{{2, 1}}}}
	}
	return s
}

func TestMarineExtraBuildingsBeforeOrAfterNormalDoNotConsumeNormalBudget(t *testing.T) {
	for _, variant := range []int{1, 2} {
		for _, up := range []bool{false, true} {
			for _, extraFirst := range []bool{false, true} {
				s := extraBuildScene(t, variant, up)
				kind := "pavilion"
				extraCell := Hex{0, 3}
				if variant == 2 {
					kind = "kiosk"
					extraCell = Hex{3, 0}
				}
				normal := Command{Kind: "choice", Buildings: []Building{{Kind: kind, Cells: []Hex{{0, 2}}}}}
				extra := Command{Kind: "choice", Choice: "extraBuilding", Buildings: []Building{{Kind: kind, Cells: []Hex{extraCell}}}}
				s = applyOK(t, s, Command{Kind: "action", Action: "build"})
				if extraFirst {
					s = applyOK(t, s, extra)
					if s.Resolution.Played != 0 || s.Resolution.Remaining != 1 || len(s.Resolution.Tasks) != 0 {
						t.Fatal("extra consumed ordinary budget")
					}
					rejectUnchanged(t, s, extra)
				} else {
					s = applyOK(t, s, normal)
					if s.Resolution.Remaining != 0 || s.Pending[0].Kind != "buildNext" {
						t.Fatal("ordinary exhaustion removed extra option")
					}
				}
				s = restoreAssociationState(t, s)
				if extraFirst {
					s = applyOK(t, s, normal)
				} else {
					s = applyOK(t, s, extra)
				}
				price := 5
				if up {
					price = 4
				}
				if s.Turn != 1 || s.Players[0].Money != 20-price {
					t.Fatal("wrong extra building price or turn", variant, up, extraFirst)
				}
				if variant == 1 && s.Players[0].Appeal != 2 {
					t.Fatal("both pavilions must give normal appeal")
				}
			}
		}
	}
}

func TestMarineExtraBuildingLocksFacePriceAndRejectsIllegalPlacement(t *testing.T) {
	s := extraBuildScene(t, 1, false)
	s = applyOK(t, s, Command{Kind: "action", Action: "build"})
	s.Players[0].Actions[0].Upgraded = true
	s.Players[0].Money = 2
	extra := Command{Kind: "choice", Choice: "extraBuilding", Buildings: []Building{{Kind: "pavilion", Cells: []Hex{{0, 2}}}}}
	rejectUnchanged(t, s, extra)
	s.Players[0].Money = 3
	s = applyOK(t, s, extra)
	if s.Players[0].Money != 0 {
		t.Fatal("nested upgrade changed locked I price")
	}
	kiosk := extraBuildScene(t, 2, false)
	kiosk = applyOK(t, kiosk, Command{Kind: "action", Action: "build", Buildings: []Building{{Kind: "kiosk", Cells: []Hex{{0, 2}}}}})
	rejectUnchanged(t, kiosk, Command{Kind: "choice", Choice: "extraBuilding", Buildings: []Building{{Kind: "kiosk", Cells: []Hex{{1, 1}}}}})
	rejectUnchanged(t, kiosk, Command{Kind: "choice", Choice: "extraBuilding", Buildings: []Building{{Kind: "pavilion", Cells: []Hex{{3, 0}}}}})
}

// Official glossary rules combined: the extra is an eligible building built
// with Build, while 217 pays normal cost, not the extra I-face surcharge.
func TestMarineExtraEngineerCopyPaysNormalPriceAndHasOneAllowance(t *testing.T) {
	for _, up := range []bool{false, true} {
		s := extraBuildScene(t, 1, up)
		s.Players[0].Played = []string{"217"}
		s = applyOK(t, s, Command{Kind: "action", Action: "build", Cells: []Hex{{0, 2}}})
		s = applyOK(t, s, Command{Kind: "choice", Choice: "extraBuilding", Buildings: []Building{{Kind: "pavilion", Cells: []Hex{{0, 3}}}}})
		s = restoreAssociationState(t, s)
		if s.Resolution.Input == nil || !contains(s.Resolution.Input.Cards, "pavilion:1") || !contains(s.Resolution.Input.Cards, "enclosure:1") {
			t.Fatal("engineer must offer both actual source kinds")
		}
		s = applyOK(t, s, Command{Kind: "choice", Target: "pavilion:1", Cells: []Hex{{1, 2}}})
		wantMoney := 13
		if up {
			wantMoney = 14
		}
		if s.Players[0].Money != wantMoney || s.Players[0].Appeal != 2 || len(s.Players[0].Enclosures) != 3 || s.Resolution != nil || s.Turn != 1 {
			t.Fatal("copy must cost ordinary 2, grant appeal and end without recursive copy")
		}
	}
}

func TestMarineExtraBuildMayBeSkippedAndDoesNotRepeatOrdinaryTypeAllowance(t *testing.T) {
	s := extraBuildScene(t, 1, false)
	s = applyOK(t, s, Command{Kind: "action", Action: "build", Cells: []Hex{{0, 2}}})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "finish"})
	if s.Players[0].Money != 18 || s.Turn != 1 {
		t.Fatal("optional extra was charged or forced")
	}
	s = marineBuildScene(t, 1, 3, true)
	s = applyOK(t, s, Command{Kind: "action", Action: "build", Buildings: []Building{{Kind: "pavilion", Cells: []Hex{{0, 2}}}}})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "extraBuilding", Buildings: []Building{{Kind: "pavilion", Cells: []Hex{{0, 3}}}}})
	rejectUnchanged(t, s, Command{Kind: "choice", Buildings: []Building{{Kind: "pavilion", Cells: []Hex{{1, 2}}}}})
}

func TestMarineExtraPlacementRewardCanFundLaterOrdinaryBuilding(t *testing.T) {
	s := extraBuildScene(t, 1, false)
	s.Players[0].Money = 3
	var reward []Hex
	for _, c := range boardFor(&s.Players[0]) {
		if c.Bonus == "money_5" && ValidateBuild(&s.Players[0], []Hex{c.Hex}, false) == nil {
			reward = []Hex{c.Hex}
			break
		}
	}
	if len(reward) == 0 {
		t.Fatal("fixture lacks a legal edge cash reward")
	}
	s = applyOK(t, s, Command{Kind: "action", Action: "build", Choice: "extraBuilding", Buildings: []Building{{Kind: "pavilion", Cells: reward}}})
	if s.Players[0].Money != 0 || s.Pending[0].Kind != "effect" {
		t.Fatal("must pay before choosing the coverage gain")
	}
	rejectUnchanged(t, s, Command{Kind: "choice", Cells: []Hex{{0, 2}}})
	s = resolveGains(t, restoreAssociationState(t, s))
	if s.Players[0].Money != 5 || !s.Resolution.ExtraBuildingDone || s.Resolution.Played != 0 {
		t.Fatal("coverage interrupted the wrong execution")
	}
	s = applyOK(t, s, Command{Kind: "choice", Cells: plainBuilding(t, s, "enclosure", 1)})
	if s.Players[0].Money != 3 || s.Players[0].Appeal != 1 || s.Turn != 1 {
		t.Fatal("earlier reward could not fund later ordinary building")
	}
}

func TestMarineExtraCanBeBetweenTwoOrdinaryIIBuildings(t *testing.T) {
	s := marineBuildScene(t, 2, 3, true)
	s = applyOK(t, s, Command{Kind: "action", Action: "build", Cells: plainBuilding(t, s, "enclosure", 1)})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "extraBuilding", Buildings: []Building{{Kind: "kiosk", Cells: plainBuilding(t, s, "kiosk", 1)}}})
	s = restoreAssociationState(t, s)
	if s.Resolution.Remaining != 2 || s.Resolution.Played != 1 {
		t.Fatal("extra lost remaining regular construction")
	}
	s = applyOK(t, s, Command{Kind: "choice", Cells: plainBuilding(t, s, "enclosure", 2)})
	if s.Players[0].Money != 12 || len(s.Players[0].Enclosures) != 3 || s.Turn != 1 {
		t.Fatal("regular-extra-regular failed")
	}
}

func TestMarineExtraBuildMultiplierRefreshesItsAllowanceAndGardenerOnlyOncePerExecution(t *testing.T) {
	s := extraBuildScene(t, 1, true)
	s.Players[0].Played = []string{"276"}
	s.Players[0].Multipliers = map[string]int{"build": 1}
	s = applyOK(t, s, Command{Kind: "action", Action: "build"})
	for n := 0; n < 2; n++ {
		if n > 0 {
			s = applyOK(t, s, Command{Kind: "choice"})
		}
		s = applyOK(t, s, Command{Kind: "choice", Choice: "extraBuilding", Buildings: []Building{{Kind: "pavilion", Cells: plainBuilding(t, s, "pavilion", 1)}}})
		s = sponsorPick(t, s, "276", "gain")
		s = applyOK(t, s, Command{Kind: "choice", Buildings: []Building{{Kind: "pavilion", Cells: plainBuilding(t, s, "pavilion", 1)}}})
		if s.Players[0].X != n+1 {
			t.Fatal("gardener counted each pavilion instead of each execution")
		}
		if n == 0 && (s.Resolution.Input == nil || s.Resolution.Input.Kind != "repeatAction") {
			t.Fatal("missing second execution")
		}
	}
	if s.Turn != 1 || s.Players[0].Money != 12 || s.Players[0].Appeal != 4 {
		t.Fatal("repeat additional builds or rewards wrong")
	}
}
