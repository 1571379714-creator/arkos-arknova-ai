package game

import (
	"encoding/json"
	"testing"
)

func TestDonationEndsTaskSelectionEvenAfterUnlockingWorker(t *testing.T) {
	for _, auto := range []bool{false, true} {
		for _, initialCP := range []int{0, 1} {
			s := supportScene(t)
			setAction(&s.Players[0], "association", 5, true)
			s.Players[0].Conservation = initialCP
			s = applyOK(t, s, Command{Kind: "action", Action: "association", Donate: auto, Tasks: []Task{{Kind: "reputation"}}})
			if !auto {
				s = applyOK(t, s, Command{Kind: "choice", Choice: "donate"})
			}
			if initialCP == 1 {
				if len(s.Pending) != 1 || s.Pending[0].Kind != "milestone" {
					t.Fatal("donation CP2 must still grant milestone choice")
				}
				raw, err := json.Marshal(s)
				if err != nil {
					t.Fatal(err)
				}
				var restored State
				if err = json.Unmarshal(raw, &restored); err != nil {
					t.Fatal(err)
				}
				s = applyOK(t, &restored, Command{Kind: "choice", Choice: "worker"})
				if s.Players[0].Available != 1 {
					t.Fatal("new worker missing")
				}
			}
			if s.Resolution != nil || s.Turn != 1 || s.Players[0].Actions[0].Kind != "association" {
				t.Fatalf("donation returned to tasks: auto=%v initialCP=%d", auto, initialCP)
			}
			if _, err := Apply(s, Command{Kind: "choice", Tasks: []Task{{Kind: "partner", Target: "africa"}}}); err == nil {
				t.Fatal("task accepted after completed donation")
			}
		}
	}
}

func TestDonationClosesOnlyCurrentMultiplierExecution(t *testing.T) {
	s := supportScene(t)
	setAction(&s.Players[0], "association", 5, true)
	s.Players[0].Conservation = 1
	s.Players[0].Multipliers = map[string]int{"association": 1}
	s = applyOK(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "reputation"}}})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "donate"})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "worker"})
	if s.Resolution == nil || s.Resolution.Input == nil || s.Resolution.Input.Kind != "repeatAction" || s.Turn != 0 || s.Players[0].Actions[4].Kind != "association" {
		t.Fatal("donation prematurely ended whole multiplier chain")
	}
	s = applyOK(t, s, Command{Kind: "choice", Tasks: []Task{{Kind: "partner", Target: "africa"}}})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "finish"})
	if s.Turn != 1 || !contains(s.Players[0].Partners, "africa") || s.Players[0].Actions[0].Kind != "association" {
		t.Fatal("next execution could not use newly unlocked worker")
	}
}

func supportScene(t *testing.T) *State {
	t.Helper()
	s, e := NewExercise("project-rewards", 771)
	if e != nil {
		t.Fatal(e)
	}
	return s
}
func TestProjectCubeBeforeRewardsAndActionFaceLocked(t *testing.T) {
	s := supportScene(t)
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "association", Tasks: []Task{{Kind: "project", Target: "110", Tier: 2}}})
	if s.Players[0].Available != 0 || s.Players[0].Conservation != 0 || s.Turn != 0 || s.Projects[0].Occupied[2] != 0 {
		t.Fatal("support cost, marker and deferred gains incorrect")
	}
	s = chooseEffect(t, s, "project_cube")
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "income_money_5"})
	if s.Players[0].Money != 25 || s.Players[0].Conservation != 0 {
		t.Fatal("cube must be resolvable first")
	}
	s = chooseEffect(t, s, "group")
	s = chooseEffect(t, s, "gain")
	if s.Pending[0].Kind != "milestone" || s.Turn != 0 {
		t.Fatal("CP2 must interrupt before action completion")
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "upgrade", Target: "association"})
	if s.Resolution != nil || s.Phase != "exerciseComplete" || s.Players[0].Conservation != 2 || s.Turn != 1 {
		t.Fatal("upgrading during Association I must not add II tasks")
	}
}
func TestProjectRewardGroupFinishesBeforeOtherGroup(t *testing.T) {
	s := supportScene(t)
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "association", Tasks: []Task{{Kind: "project", Target: "110", Tier: 2}}})
	s = chooseEffect(t, s, "group")
	if len(s.Resolution.Groups[0]) != 1 || s.Resolution.Groups[0][0].Op != "gain" {
		t.Fatal("project group must be nested atomically")
	}
	s = chooseEffect(t, s, "gain")
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "worker"})
	s = chooseEffect(t, s, "project_cube")
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "worker_1"})
	if s.Players[0].Workers != 3 || s.Players[0].Available != 2 || s.Players[0].Conservation != 2 {
		t.Fatal("immediate workers lost or spent incorrectly")
	}
}
func TestActivatedProjectIncomeResolvesInBreakAndIsNotOneShot(t *testing.T) {
	s := supportScene(t)
	s.Exercise = ""
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "association", Tasks: []Task{{Kind: "project", Target: "110", Tier: 2}}})
	s = chooseEffect(t, s, "project_cube")
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "income_money_5"})
	s = chooseEffect(t, s, "group")
	s = chooseEffect(t, s, "gain")
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "worker"})
	for i := range s.Players {
		s.Discard = append(s.Discard, s.Players[i].Hand...)
		s.Players[i].Hand = nil
	}
	s.Break = s.BreakLimit
	s = applyOK(t, s, Command{Kind: "action", Player: 1, Action: "build", Mode: "x"})
	if s.Resolution == nil || s.Resolution.Action != "break" || s.Resolution.Player != 0 {
		t.Fatal("income choice must be continued in turn order")
	}
	s = chooseEffect(t, s, "gain")
	s = chooseEffect(t, s, "appeal_income")
	s = chooseEffect(t, s, "kiosk_income")
	s = chooseEffect(t, s, "map_income")
	if s.Players[0].Money != 40 || s.InBreak || s.Resolution != nil || s.Turn != 2 || s.Round != 2 {
		t.Fatal("income or break continuation mismatch", s.Players[0].Money, s.Turn, s.Round)
	}
}
func TestAssociationRepeatedTaskKindsCannotBeHiddenAsRelease(t *testing.T) {
	s := supportScene(t)
	setAction(&s.Players[0], "association", 5, true)
	s.Players[0].X = 5
	s.Players[0].Workers = 4
	s.Players[0].Available = 4
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "association", Boost: 5, Tasks: []Task{{Kind: "project", Target: "110", Tier: 2}}})
	s = chooseEffect(t, s, "project_cube")
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "money_12"})
	s = chooseEffect(t, s, "group")
	s = chooseEffect(t, s, "gain")
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "upgrade", Target: "build"})
	if _, e := Apply(s, Command{Kind: "choice", Player: 0, Tasks: []Task{{Kind: "release", Target: "118", Animal: "401", Tier: 0}}}); e == nil {
		t.Fatal("release used as a different task type to evade once-per-action rule")
	}
}
