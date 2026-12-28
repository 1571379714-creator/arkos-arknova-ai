package game

import (
	"encoding/json"
	"os"
	"testing"
)

func TestMarineFollowupClientTrace(t *testing.T) {
	path := os.Getenv("ARKNOVA_MARINE_FOLLOWUP_TRACE")
	if path == "" {
		t.Skip("developer UI trace")
	}
	type trace struct {
		States   []View    `json:"states"`
		Commands []Command `json:"commands"`
	}
	result := map[string]trace{}
	for _, name := range []string{"coupon", "cash", "hire", "workers"} {
		s := marineSponsorsScene(t, 3, 3, true, "405", "223", "225")
		cmds := []Command{}
		switch name {
		case "coupon":
			s = applyOK(t, s, Command{Kind: "action", Action: "sponsors"})
			cmds = append(cmds, Command{Kind: "choice", Choice: "discount", Discard: []string{"405"}}, Command{Kind: "choice", Cards: []string{"223"}, SponsorDiscount: true})
		case "cash":
			s = applyOK(t, s, Command{Kind: "action", Action: "sponsors", Mode: "money"})
			cmds = append(cmds, Command{Kind: "choice", Choice: "skip"}, Command{Kind: "choice", Choice: "money", Discard: []string{"405"}})
		case "hire":
			s = associationTwoScene(t, 5, false)
			s.Players[0].Workers = 2
			s.Players[0].Available = 2
			s = applyOK(t, s, Command{Kind: "action", Action: "association"})
			cmds = append(cmds, Command{Kind: "choice", Tasks: []Task{{Kind: "hire"}}})
		case "workers":
			s = associationTwoScene(t, 3, true)
			s = applyOK(t, s, Command{Kind: "action", Action: "association"})
			cmds = append(cmds, Command{Kind: "choice", Tasks: []Task{{Kind: "university", Target: "science", ExtraWorkers: 1}}}, Command{Kind: "choice", Tasks: []Task{{Kind: "partner", Target: "africa", ExtraWorkers: 1}}})
		}
		tr := trace{States: []View{s.Project(0)}, Commands: cmds}
		for _, c := range cmds {
			s = applyOK(t, restoreAssociationState(t, s), c)
			tr.States = append(tr.States, s.Project(0))
		}
		result[name] = tr
	}
	b, err := json.Marshal(result)
	if err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(path, b, 0600); err != nil {
		t.Fatal(err)
	}
}
