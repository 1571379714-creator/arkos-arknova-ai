package game

import (
	"encoding/json"
	"os"
	"strings"
	"testing"
)

func TestSponsorFourISnapsBeforeMainWithoutFeeOrRefill(t *testing.T) {
	s := marineSponsorsScene(t, 4, 5, false, "202", "405")
	s.Display = []string{"401", "402", "403", "404", "406", "223"}
	s.Players[0].Money = 0
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors"})
	rejectUnchanged(t, s, Command{Kind: "choice", Discard: []string{"405"}, Slots: []int{5}})
	rejectUnchanged(t, s, Command{Kind: "choice", Discard: []string{"202"}, Slots: []int{0}})
	before := s
	command := Command{Kind: "choice", Discard: []string{"202"}, Slots: []int{5}}
	s = applyOK(t, s, command)
	if reason := RollbackBoundary(before, s, command); reason != "" {
		t.Fatal("known public exchange unexpectedly blocks undo", reason)
	}
	if len(s.Project(1).Players[0].Hand) != 0 || strings.Contains(s.Messages[len(s.Messages)-2], "202") {
		t.Fatal("discard cost disclosed private hand")
	}
	if !contains(s.Players[0].Hand, "223") || !contains(s.Discard, "202") || s.Display[5] != "" || s.Players[0].Money != 0 || s.Pending[0].Kind != "sponsorNext" {
		t.Fatal("snap source, discard, fee, refill or continuation")
	}
	s = restoreAssociationState(t, s)
	s = applyOK(t, s, Command{Kind: "choice", Cards: []string{"223"}})
	s = resolveGains(t, s)
	if !contains(s.Players[0].Played, "223") || s.Turn != 1 {
		t.Fatal("snapped card was not available for main action")
	}
}

func TestSponsorFourIIBuildingRewardsResolveBeforeIncomeAndBreak(t *testing.T) {
	s := marineSponsorsScene(t, 4, 1, true, "405", "271")
	s.Players[0].Actions[1].Upgraded = true
	s.Break = s.BreakLimit - 1
	cells := sponsorPlacement(t, s, "271")
	d, _ := s.definition("271")
	cost := d.Sponsor.Level
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors", Mode: "money"})
	s = applyOK(t, s, Command{Kind: "choice", Discard: []string{"405"}, Cards: []string{"271"}, Cells: cells})
	if s.Players[0].Money != 20-cost || s.Round != 1 || s.InBreak || len(s.Players[0].Enclosures) != 1 {
		t.Fatal("income or break ran before building rewards")
	}
	if s.Resolution == nil || s.Resolution.Action != "track_bonus" || len(s.Resolution.Groups) == 0 {
		t.Fatal("missing building continuation")
	}
	s = restoreAssociationState(t, s)
	for s.Resolution != nil && len(s.Pending) > 0 && s.Pending[0].Kind == "effect" {
		e := s.Resolution.Groups[0][0]
		s = applyOK(t, s, Command{Kind: "choice", Choice: e.ID})
	}
	if s.Resolution != nil && s.Resolution.Action == "sponsors" && s.Resolution.SponsorWindow == "before" {
		t.Fatal("reoffered paid exchange")
	}
}

// Optional developer export: a client fixture backed by real reducer states.
// It is not a production exercise, API override or a server snapshot shortcut.
func TestSponsorFourClientTrace(t *testing.T) {
	path := os.Getenv("ARKNOVA_SPONSOR_FOUR_TRACE")
	if path == "" {
		t.Skip("developer trace export")
	}
	type trace struct {
		States   []View    `json:"states"`
		Commands []Command `json:"commands"`
		Cells    []Hex     `json:"cells,omitempty"`
	}
	result := map[string]trace{}
	for _, name := range []string{"snap", "paid", "building"} {
		up := name != "snap"
		ids := []string{"202", "405"}
		if up {
			ids = []string{"405", "223"}
		}
		if name == "building" {
			ids = []string{"405", "271"}
		}
		s := marineSponsorsScene(t, 4, 5, up, ids...)
		s.Display = []string{"401", "402", "403", "404", "406", "223"}
		mode := ""
		if up {
			mode = "money"
			setAction(&s.Players[0], "sponsors", 2, true)
			s.Players[0].Actions[1].Variant = 4
		}
		cells := []Hex{}
		if name == "building" {
			for i := range s.Players[0].Actions {
				if s.Players[0].Actions[i].Kind == "build" {
					s.Players[0].Actions[i].Upgraded = true
				}
			}
			cells = sponsorPlacement(t, s, "271")
		}
		if name == "paid" {
			s.Players[0].Money = 0
		}
		s = applyOK(t, s, Command{Kind: "action", Action: "sponsors", Mode: mode})
		cmds := []Command{{Kind: "choice", Discard: []string{"202"}, Slots: []int{5}}, {Kind: "choice", Cards: []string{"223"}}}
		if name == "paid" {
			cmds = []Command{{Kind: "choice", Choice: "skip"}, {Kind: "choice", Discard: []string{"405"}, Cards: []string{"223"}}}
		}
		if name == "building" {
			cmds = []Command{{Kind: "choice", Discard: []string{"405"}, Cards: []string{"271"}, Cells: cells}}
		}
		tr := trace{States: []View{s.Project(0)}, Commands: cmds, Cells: cells}
		for _, c := range cmds {
			s = applyOK(t, restoreAssociationState(t, s), c)
			tr.States = append(tr.States, s.Project(0))
		}
		result[name] = tr
	}
	raw, err := json.Marshal(result)
	if err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(path, raw, 0600); err != nil {
		t.Fatal(err)
	}
}

func TestSponsorFourIIncomeAfterWindowAndNoDeckSubstitute(t *testing.T) {
	s := marineSponsorsScene(t, 4, 2, false, "202")
	s.Display = []string{"401", "223"}
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors", Mode: "money"})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "skip"})
	if s.Players[0].Money != 22 || s.Resolution.SponsorWindow != "after" {
		t.Fatal("income must precede after window")
	}
	rejectUnchanged(t, s, Command{Kind: "choice", Discard: []string{"202"}, Choice: "deck"})
	s = applyOK(t, s, Command{Kind: "choice", Discard: []string{"202"}, Slots: []int{1}})
	if !contains(s.Players[0].Hand, "223") || s.Turn != 1 || s.Break != 2 {
		t.Fatal("after income snap")
	}
}

func TestSponsorFourIIIncomeFundsPaidCardButCannotBePreSpent(t *testing.T) {
	s := marineSponsorsScene(t, 4, 2, true, "405", "223")
	s.Players[0].Money = 0
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors", Mode: "money"})
	rejectUnchanged(t, s, Command{Kind: "choice", Discard: []string{"405"}, Cards: []string{"223"}})
	rejectUnchanged(t, s, Command{Kind: "choice", Discard: []string{"223"}, Cards: []string{"223"}})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "skip"})
	s = restoreAssociationState(t, s)
	s = applyOK(t, s, Command{Kind: "choice", Discard: []string{"405"}, Cards: []string{"223"}})
	s = resolveGains(t, s)
	if s.Players[0].Money != 1 || !contains(s.Players[0].Played, "223") || s.Break != 2 || s.Turn != 1 {
		t.Fatal("post income cost or parent flow", s.Players[0].Money, s.Turn)
	}
}

func TestSponsorFourIIHasNoExtraWhenPlayingOrdinarily(t *testing.T) {
	s := marineSponsorsScene(t, 4, 2, true, "223")
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors", Cards: []string{"223"}})
	s = resolveGains(t, s)
	if s.Turn != 1 || s.Players[0].Money != 20 {
		t.Fatal("II carried I ability into ordinary sponsor play")
	}
}

func TestSponsorFourIIHighLevelRequirementsAndBuildingRollback(t *testing.T) {
	s := marineSponsorsScene(t, 4, 1, true, "405", "202")
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors", Mode: "money"})
	rejectUnchanged(t, s, Command{Kind: "choice", Discard: []string{"405"}, Cards: []string{"202"}})
	s.Players[0].Universities = []string{"science"}
	s = applyOK(t, s, Command{Kind: "choice", Discard: []string{"405"}, Cards: []string{"202"}})
	s = sponsorPick(t, s, "202", "gain")
	s = resolveGains(t, s)
	if s.Players[0].Money != 17 || s.Turn != 1 || s.Players[0].Reputation != 1 {
		t.Fatal("level5 card must ignore power1 budget but keep requirements", s.Players[0])
	}
	s = marineSponsorsScene(t, 4, 1, true, "405", "271")
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors", Mode: "money"})
	rejectUnchanged(t, s, Command{Kind: "choice", Discard: []string{"405"}, Cards: []string{"271"}, Cells: []Hex{{99, 99}}})
}

func TestSponsorFourRepeatRenewsExtraAndDefersBreak(t *testing.T) {
	s := marineSponsorsScene(t, 4, 2, true, "405", "202", "406", "223")
	s.Players[0].Universities = []string{"science"}
	s.Players[0].Multipliers = map[string]int{"sponsors": 1}
	s.Break = s.BreakLimit - 1
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors", Mode: "money"})
	s = applyOK(t, s, Command{Kind: "choice", Discard: []string{"405"}, Cards: []string{"202"}})
	s = sponsorPick(t, s, "202", "gain")
	s = resolveGains(t, s)
	if s.Resolution.Input.Kind != "repeatAction" || s.Round != 1 {
		t.Fatal("break interrupted multiplier")
	}
	s = applyOK(t, s, Command{Kind: "choice", Mode: "money"})
	if s.Resolution.Input.Kind != "marineSponsorFour" || s.Resolution.SponsorExtraUsed {
		t.Fatal("second extra not renewed")
	}
	s = applyOK(t, s, Command{Kind: "choice", Choice: "skip"})
	s = applyOK(t, s, Command{Kind: "choice", Discard: []string{"406"}, Cards: []string{"223"}})
	s = resolveGains(t, s)
	if !contains(s.Players[0].Played, "223") || s.Players[0].Money != 20 {
		t.Fatal("both extra payments or both incomes", s.Players[0].Money)
	}
}

func coverHollywood(s *State, id string) {
	p := &s.Players[0]
	p.MapID = id
	for i, h := range specialFor(p).Cells {
		p.Enclosures = append(p.Enclosures, Enclosure{ID: 100 + i, Kind: "pavilion", Cells: []Hex{{h[0], h[1]}}})
	}
}
func TestHollywoodSponsorLevelAppliesToBudgetAndPaidSources(t *testing.T) {
	for _, mapID := range []string{"8", "8a"} {
		s := marineSponsorsScene(t, 0, 2, false, "223")
		coverHollywood(s, mapID)
		s = applyOK(t, s, Command{Kind: "action", Action: "sponsors", Cards: []string{"223"}})
		s = resolveGains(t, s)
		if s.Turn != 1 || s.Project(0).Players[0].SponsorLevelDiscount != 1 {
			t.Fatal("ordinary discounted budget", mapID)
		}
		for _, source := range []string{"marketing", "253", "sponsors_4"} {
			s = marineSponsorsScene(t, 4, 2, true, "405", "223")
			coverHollywood(s, mapID)
			s.Players[0].Money = 2
			if source == "sponsors_4" {
				s = applyOK(t, s, Command{Kind: "action", Action: "sponsors", Mode: "money"})
				s = applyOK(t, s, Command{Kind: "choice", Discard: []string{"405"}, Cards: []string{"223"}})
			} else {
				s.Resolution = &Resolution{Player: 0, Action: "track_bonus", Phase: "after", Closed: true}
				if source == "253" {
					s.Players[0].Played = []string{"253"}
					s.Players[0].CardTokens = map[string]int{"253": 1}
				}
				if err := s.playPaidSponsor(Command{Cards: []string{"223"}}, source); err != nil {
					t.Fatal(source, err)
				}
			}
			want := 0
			if source == "sponsors_4" {
				want = 4
			}
			if s.Players[0].Money != want {
				t.Fatal("discounted payment", mapID, source, s.Players[0].Money)
			}
		}
	}
	s := marineSponsorsScene(t, 0, 2, false, "223")
	coverHollywood(s, "8")
	s.Players[0].Enclosures = s.Players[0].Enclosures[:2]
	rejectUnchanged(t, s, Command{Kind: "action", Action: "sponsors", Cards: []string{"223"}})
}
