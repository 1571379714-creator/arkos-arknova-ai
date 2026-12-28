//go:build rlbridge

package game

import "testing"

func TestRLProjectPaymentsRetainOptionalOverpayment(t *testing.T) {
	s := supportScene(t)
	p := &s.Players[0]
	p.Played = append(p.Played, "215", "218")
	p.CardTokens = map[string]int{"215": 1, "218": 1}
	p.BonusTiles = []string{"base_project_requirement_icon_1"}
	task := Task{Kind: "project", Target: "110", Tier: 2}
	if _, e := s.CheckSupport(0, "110", 2, ""); e != nil {
		t.Fatal("fixture must already qualify without payment", e)
	}
	options := s.rlProjectPayments(0, task)
	if len(options) != 8 {
		t.Fatalf("all eight optional payment subsets must remain, got %d", len(options))
	}
	// Soundness is checked at the enclosing rule reducer, not only its metric helper.
	for _, pay := range options {
		c := Command{Kind: "action", Player: 0, Action: "association", Tasks: []Task{task}, UseBonus: pay.UseBonus, SpendCardTokens: pay.SpendCardTokens}
		next, e := Apply(s, c)
		if e != nil {
			t.Fatal(e)
		}
		for _, id := range []string{"215", "218"} {
			want := 1
			if contains(pay.SpendCardTokens, id) {
				want = 0
			}
			if next.Players[0].CardTokens[id] != want {
				t.Fatal("selected payment was not executed")
			}
		}
	}
	// The candidates returned to the policy must include every payment, even
	// though the zero-payment command was sufficient before this change.
	found := map[int]bool{}
	for _, c := range rlAssociationCommands(s, p) {
		if len(c.Tasks) != 1 || c.Tasks[0].Target != "110" || c.Tasks[0].Tier != 2 {
			continue
		}
		mask := 0
		if c.UseBonus != "" {
			mask |= 1
		}
		if contains(c.SpendCardTokens, "215") {
			mask |= 2
		}
		if contains(c.SpendCardTokens, "218") {
			mask |= 4
		}
		found[mask] = true
	}
	if len(found) != 8 {
		t.Fatalf("adapter omitted optional payments: %v", found)
	}
}

func TestRLProjectPaymentsRejectMissingTokensAndPublishedRow(t *testing.T) {
	s := supportScene(t)
	p := &s.Players[0]
	p.Played = append(p.Played, "215", "218")
	p.CardTokens = map[string]int{"215": 0, "218": 1}
	p.BonusTiles = []string{"base_project_requirement_icon_1"}
	task := Task{Kind: "project", Target: "110", Tier: 2}
	for _, c := range s.rlProjectPayments(0, task) {
		if contains(c.SpendCardTokens, "215") {
			t.Fatal("empty source exposed")
		}
	}
	for i := range s.Projects {
		if s.Projects[i].ID == "110" {
			s.Projects[i].Row = "published"
		}
	}
	opts := s.rlProjectPayments(0, task)
	if len(opts) != 1 || opts[0].UseBonus != "" || len(opts[0].SpendCardTokens) != 0 {
		t.Fatal("published row exposed substitution", opts)
	}
}

func TestRLAnimalOptionalRequirementTileIsNotOmitted(t *testing.T) {
	s := animalDrawContractFixture(t)
	s.Pending = []Choice{{Kind: "animalNext", Player: 0, Count: 2}}
	s.Players[0].BonusTiles = []string{"ignore_animal_requirements_3"}
	d, e := RLObserve(s)
	if e != nil {
		t.Fatal(e)
	}
	seen := map[string]bool{}
	for _, c := range d.Candidates {
		if len(c.Cards) == 1 && c.Cards[0] == "401" && len(c.Enclosures) == 1 && c.Enclosures[0] == 1 {
			if _, e := Apply(s, c); e != nil {
				t.Fatal(e)
			}
			seen[c.UseBonus] = true
		}
	}
	if !seen[""] || !seen["ignore_animal_requirements_3"] {
		t.Fatal("optional nonminimal tile spending missing", seen)
	}
}
