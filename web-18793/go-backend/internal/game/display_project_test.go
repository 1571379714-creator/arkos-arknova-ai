package game

import (
	"encoding/json"
	"reflect"
	"testing"
)

func displayProjectScene(t *testing.T) *State {
	s := supportScene(t)
	s.Ruleset = "marine"
	p := &s.Players[0]
	p.Hand = nil
	p.Played = []string{"401"}
	p.Reputation = 2
	p.Money = 10
	setAction(p, "association", 5, true)
	s.Display = []string{"402", "131", "407", "408", "409", "410"}
	return s
}

func TestDisplayProjectSupportPaysAndDefersRefill(t *testing.T) {
	s := displayProjectScene(t)
	before, _ := json.Marshal(s)
	plan, err := s.CheckSupport(0, "131", 2, "")
	if err != nil || !plan.Publish {
		t.Fatal(plan, err)
	}
	if got := s.Project(0).AssociationProjectOptions["131"]; !reflect.DeepEqual(got, []int{2}) {
		t.Fatal("display tier missing", got)
	}
	after, _ := json.Marshal(s)
	if string(before) != string(after) {
		t.Fatal("read-only projection mutated state")
	}
	deck := append([]string{}, s.Deck...)
	s = applyOK(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "project", Target: "131", Tier: 2}}})
	if s.Players[0].Money != 8 || s.Display[1] != "" || !reflect.DeepEqual(deck, s.Deck) {
		t.Fatal("wrong payment or premature refill")
	}
	if contains(s.Players[0].Hand, "131") || !contains(s.Players[0].Claimed, "131") {
		t.Fatal("project not supported directly")
	}
	found := false
	for _, q := range s.Projects {
		if q.ID == "131" {
			found = q.Row == "published" && q.Occupied[2] == 0
		}
	}
	if !found {
		t.Fatal("project not published/occupied")
	}
	t.Log("contentHash", ContentHash())
}

func TestDisplayProjectRejectsWrongFaceRangeMoneyAndRequirements(t *testing.T) {
	for _, condition := range []string{"face", "range", "money", "requirement"} {
		t.Run(condition, func(t *testing.T) {
			s := displayProjectScene(t)
			switch condition {
			case "face":
				setAction(&s.Players[0], "association", 5, false)
			case "range":
				s.Players[0].Reputation = 0
			case "money":
				s.Players[0].Money = 1
			case "requirement":
				s.Players[0].Played = nil
			}
			if len(s.Project(0).AssociationProjectOptions["131"]) != 0 {
				t.Fatal("illegal project option exposed")
			}
			rejectUnchanged(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "project", Target: "131", Tier: 2}}})
		})
	}
}

func TestDisplayProjectLockedFaceAndHandProjectsRemainFree(t *testing.T) {
	s := displayProjectScene(t)
	s.Resolution = &Resolution{Player: 0, Action: "association", Upgraded: false}
	if _, err := s.CheckSupport(0, "131", 2, ""); err == nil {
		t.Fatal("current upgraded face overrode locked Association I")
	}
	s.Resolution = nil
	setAction(&s.Players[0], "association", 5, false)
	s.Players[0].Hand = []string{"131"}
	s.Display[1] = ""
	s.Players[0].Money = 0
	s = applyOK(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "project", Target: "131", Tier: 2}}})
	if s.Players[0].Money != 0 || !contains(s.Players[0].Claimed, "131") {
		t.Fatal("hand project charged or blocked")
	}
}
