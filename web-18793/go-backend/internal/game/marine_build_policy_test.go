package game

import "testing"

func TestMarineBuildFourWith219PaysNormalCostAndRewardsAtMostOnce(t *testing.T) {
	for _, up := range []bool{false, true} {
		s := marineBuildScene(t, 4, 2, up)
		s.Players[0].Played = []string{"219"}
		s = applyOK(t, s, Command{Kind: "action", Action: "build", Cells: []Hex{{0, 0}, {0, 1}}})
		s = resolveGains(t, s)
		want := 16
		if up {
			want = 18
		}
		if s.Players[0].Money != want || s.Turn != 1 || len(s.Players[0].Enclosures) != 1 {
			t.Fatalf("face II=%v: money=%d turn=%d", up, s.Players[0].Money, s.Turn)
		}
	}
	s := marineBuildScene(t, 4, 2, true)
	s.Players[0].Played = []string{"219"}
	s.Players[0].Money = 3
	rejectUnchanged(t, s, Command{Kind: "action", Action: "build", Cells: []Hex{{0, 0}, {0, 1}}})
}

func TestMarineBuildFourEngineerSharesTerrainLimitAndReward(t *testing.T) {
	for _, up := range []bool{false, true} {
		s := marineBuildScene(t, 4, 1, up)
		s.Players[0].Played = []string{"217"}
		s = applyOK(t, s, Command{Kind: "action", Action: "build", Cells: []Hex{{0, 2}}})
		if s.Resolution.Input.Kind != "engineerCopy" {
			t.Fatal("missing engineer window")
		}
		s = applyOK(t, s, Command{Kind: "choice", Target: "enclosure:1", Cells: []Hex{{0, 1}}})
		s = resolveGains(t, s)
		want := 14
		if up {
			want = 18
		}
		if s.Players[0].Money != want || s.Turn != 1 || len(s.Players[0].Enclosures) != 2 {
			t.Fatal("wrong copy outcome", up, s.Players[0].Money, s.Turn)
		}

		s = marineBuildScene(t, 4, 1, up)
		s.Players[0].Played = []string{"217"}
		s = applyOK(t, s, Command{Kind: "action", Action: "build", Cells: []Hex{{0, 0}}})
		s = resolveGains(t, s)
		rejectUnchanged(t, s, Command{Kind: "choice", Target: "enclosure:1", Cells: []Hex{{0, 1}}})
		s = applyOK(t, s, Command{Kind: "choice", Choice: "skip"})
		if s.Turn != 1 {
			t.Fatal("rejected copy cannot be skipped")
		}
	}
	s := marineBuildScene(t, 4, 1, true)
	s.Players[0].Played = []string{"217", "219"}
	s = applyOK(t, s, Command{Kind: "action", Action: "build", Cells: []Hex{{0, 0}}})
	s = resolveGains(t, s)
	s = applyOK(t, s, Command{Kind: "choice", Target: "enclosure:1", Cells: []Hex{{0, 1}}})
	s = resolveGains(t, s)
	if s.Players[0].Money != 18 || s.Turn != 1 {
		t.Fatal("219 engineer terrain must not award another 2", s.Players[0].Money)
	}
}

func TestMarineBuildExtraOnlyCanCompleteBothFaces(t *testing.T) {
	for _, variant := range []int{1, 2} {
		for _, up := range []bool{false, true} {
			s := extraBuildScene(t, variant, up)
			before := len(s.Players[0].Enclosures)
			s = applyOK(t, s, Command{Kind: "action", Action: "build"})
			rejectUnchanged(t, s, Command{Kind: "choice", Choice: "finish"})
			kind, cell := "pavilion", Hex{0, 3}
			if variant == 2 {
				kind, cell = "kiosk", Hex{3, 0}
			}
			s = applyOK(t, s, Command{Kind: "choice", Choice: "extraBuilding", Buildings: []Building{{Kind: kind, Cells: []Hex{cell}}}})
			if s.Resolution.Played != 0 || s.Resolution.Remaining != 1 {
				t.Fatal("extra consumed normal strength")
			}
			s = applyOK(t, s, Command{Kind: "choice", Choice: "finish"})
			price := 3
			if up {
				price = 2
			}
			if s.Turn != 1 || s.Players[0].Money != 20-price || len(s.Players[0].Enclosures) != before+1 || s.Players[0].Actions[0].Kind != "build" {
				t.Fatal("extra-only completion", variant, up)
			}
		}
	}
}
