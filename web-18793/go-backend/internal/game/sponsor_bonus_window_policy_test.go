package game

import "testing"

func TestGardenerIndependentGrayMarketingUsesOneBonusWindow(t *testing.T) {
	s := sponsorScene(t, "280")
	s.Exercise = ""
	s.Players[0].Played = []string{"276"}
	s.Players[0].BonusTiles = []string{"marketing"}
	s = applyOK(t, s, Command{Kind: "useBonus", Choice: "marketing"})
	if s.Resolution.Action != "pre_action_bonus" {
		t.Fatal("gray tile did not open an independent bonus window")
	}
	s = applyOK(t, s, Command{Kind: "choice", Cards: []string{"280"}})
	s = sponsorPick(t, s, "280", "optional_relocate_buildings")
	s = applyOK(t, s, Command{Kind: "choice", Choice: "skip"})
	for _, e := range s.Resolution.Groups[0] {
		if e.Sponsor != nil && e.Sponsor.Op == "optional_build" && e.Sponsor.Building == "pavilion" {
			s = applyOK(t, s, Command{Kind: "choice", Choice: e.ID})
			break
		}
	}
	s = applyOK(t, s, Command{Kind: "choice", Target: "pavilion", Cells: plainBuilding(t, s, "pavilion", 1)})
	s = sponsorPick(t, s, "276", "gain")
	s = resolveGains(t, s)
	// Reconstruction also offers a kiosk; decline it to close the gray operation.
	if s.Resolution != nil && len(s.Resolution.Groups) > 0 {
		s = sponsorPick(t, s, "280", "optional_build")
		s = applyOK(t, s, Command{Kind: "choice", Choice: "skip"})
	}
	if s.Players[0].X != 1 || s.Players[0].Appeal != 1 || s.Turn != 0 || s.Resolution != nil {
		t.Fatal("independent gray operation omitted X or consumed the normal action", s.Turn, s.Players[0].X)
	}
}

func TestGardenerBonusChildrenShareOuterWindowAndSeparateOperationRefreshes(t *testing.T) {
	for _, normalParent := range []bool{false, true} {
		t.Run(map[bool]string{false: "independent", true: "inside-action"}[normalParent], func(t *testing.T) {
			s := sponsorScene(t)
			s.Players[0].Played = []string{"276"}
			outer := &Resolution{Player: 0, Action: "pre_action_bonus", Phase: "after", Closed: true}
			if normalParent {
				outer.Action = "animals"
				outer.BuildingTriggers = map[string]bool{"0:276": true}
			}
			s.ResolutionStack = []*Resolution{outer}
			s.Resolution = &Resolution{Player: 0, Action: "track_bonus", Phase: "after", Closed: true}
			if err := s.executeTrackTile("posturing_3"); err != nil {
				t.Fatal(err)
			}
			if err := s.resumeResolution(); err != nil {
				t.Fatal(err)
			}
			for i := 0; i < 3; i++ {
				s = chooseEffect(t, s, "free_build_choice")
				s = applyOK(t, s, Command{Kind: "choice", Target: "pavilion", Cells: plainBuilding(t, s, "pavilion", 1)})
				if i == 0 && !normalParent {
					s = sponsorPick(t, s, "276", "gain")
				}
				s = resolveGains(t, s)
			}
			want := 1
			if normalParent {
				want = 0
			}
			if s.Players[0].X != want || s.Players[0].Appeal != 3 {
				t.Fatal("nested bonus did not share its owning window", s.Players[0].X)
			}
			if normalParent {
				return
			}
			// A second independent operation has a fresh limit. Real choices still
			// pass through Apply; no trigger or gain is injected directly.
			s.Phase = "playing"
			s.Resolution = &Resolution{Player: 0, Action: "track_bonus", Phase: "after", Closed: true}
			if err := s.executeTrackTile("posturing_3"); err != nil {
				t.Fatal(err)
			}
			if err := s.resumeResolution(); err != nil {
				t.Fatal(err)
			}
			s = chooseEffect(t, s, "free_build_choice")
			s = applyOK(t, s, Command{Kind: "choice", Target: "pavilion", Cells: plainBuilding(t, s, "pavilion", 1)})
			s = sponsorPick(t, s, "276", "gain")
			s = resolveGains(t, s)
			if s.Players[0].X != 2 {
				t.Fatal("new independent bonus inherited the old used allowance")
			}
		})
	}
}
