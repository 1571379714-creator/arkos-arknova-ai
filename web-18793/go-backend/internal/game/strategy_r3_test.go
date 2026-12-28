package game

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"math"
	"reflect"
	"testing"
)

func testHashR3(s *State) string {
	b, _ := json.Marshal(s)
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:])
}

func setActionSlotR3(p *Player, kind string, slot int, upgraded bool) {
	_ = moveAction(p, kind, slot)
	for i := range p.Actions {
		if p.Actions[i].Kind == kind {
			p.Actions[i].Upgraded = upgraded
		}
	}
}

// 1. Gate 1: Test X boost enables Association project when owned X can reach power 5
func TestR3BoostHorizonSupportsProjectWithOwnedX(t *testing.T) {
	s := supportScene(t)
	p := &s.Players[0]
	p.Money = 50
	p.X = 2
	p.Workers, p.Available = 4, 4
	p.Reputation = 9
	p.Partners = []string{"africa", "asia", "europe", "americas"}
	for _, id := range []string{"science", "reputation", "hand"} {
		if len(p.Universities) == 3 {
			break
		}
		if !contains(p.Universities, id) {
			p.Universities = append(p.Universities, id)
		}
	}
	setActionSlotR3(p, "association", 3, false)

	m, v, err := stableStrategyModel(s, 0)
	if err != nil {
		t.Fatal(err)
	}

	ctrlHorizon := newStrategyHorizon(m, v, 0, ConfigReleasedControlPolicy())
	oldProbe := ctrlHorizon.probe("association", 3, false)
	if len(oldProbe.command.Tasks) > 0 && oldProbe.command.Tasks[0].Kind == "project" {
		t.Fatal("control should not bypass strength five requirement")
	}

	coreHorizon := newStrategyHorizon(m, v, 0, ConfigLegacyCorePolicy())
	newProbe := coreHorizon.probe("association", 3, false)
	if !newProbe.legal {
		t.Fatal("legacy-core probe for association must be legal")
	}
	if len(newProbe.command.Tasks) != 1 || newProbe.command.Tasks[0].Kind != "project" || newProbe.command.Boost != 2 {
		t.Fatalf("core probe expected project task with boost 2, got: %+v", newProbe.command)
	}

	p.X = 1
	m1, v1, _ := stableStrategyModel(s, 0)
	shortHorizon := newStrategyHorizon(m1, v1, 0, ConfigLegacyCorePolicy())
	shortProbe := shortHorizon.probe("association", 3, false)
	if len(shortProbe.command.Tasks) > 0 && shortProbe.command.Tasks[0].Kind == "project" {
		t.Fatal("probe must not invent missing X tokens")
	}
}

// 2. Gate 1: Test distinct standard housing readiness using bipartite matroid matching
func TestR3DistinctStandardHousingReadiness(t *testing.T) {
	s := mapped(t, "0")
	p := &s.Players[0]
	p.Enclosures = []Enclosure{
		{ID: 1, Kind: "enclosure", Cells: []Hex{{0, 0}, {0, 1}}},
		{ID: 2, Kind: "enclosure", Cells: []Hex{{1, 0}, {1, 1}, {1, 2}, {1, 3}}},
	}
	known := map[string]bool{"401": true, "402": true, "403": true}
	p.Hand = []string{"401", "402", "403"}

	options := strategyReadyHousingOptions(s, p, known)
	estimate := strategyMatchReadyHousing(options)

	if len(estimate.Assignments) > 2 {
		t.Fatalf("expected at most 2 assignments for 2 enclosures, got %d", len(estimate.Assignments))
	}
	assignedEnclosures := map[int]bool{}
	for card, encID := range estimate.Assignments {
		if assignedEnclosures[encID] {
			t.Fatalf("enclosure %d assigned to multiple cards, including %s", encID, card)
		}
		assignedEnclosures[encID] = true
	}
}

// 3. Gate 1: Test Map 11 allows 5 upgrades while ordinary maps allow 4
func TestR3Map11UpgradeLimitAwareness(t *testing.T) {
	pMap11 := &Player{MapID: "11"}
	pMap0 := &Player{MapID: "0"}

	if lim := strategyUpgradeLimit(pMap11); lim != 5 {
		t.Fatalf("expected map 11 limit 5, got %d", lim)
	}
	if lim := strategyUpgradeLimit(pMap0); lim != 4 {
		t.Fatalf("expected map 0 limit 4, got %d", lim)
	}

	policy := ConfigLegacyFullPolicy()
	pMap11.Actions = []ActionCard{
		{Kind: "animals", Upgraded: true},
		{Kind: "build", Upgraded: true},
		{Kind: "cards", Upgraded: true},
		{Kind: "association", Upgraded: true},
		{Kind: "sponsors", Upgraded: false},
	}
	if res := strategyUpgradeResidual(pMap11, policy); res <= 0 {
		t.Fatalf("expected positive upgrade residual for map 11 with 4 upgrades, got %f", res)
	}

	pMap0.Actions = pMap11.Actions
	if res := strategyUpgradeResidual(pMap0, policy); res != 0 {
		t.Fatalf("expected 0 upgrade residual for map 0 with 4 upgrades, got %f", res)
	}
}

// 4. Gate 1: Test Phase investment explicit boundaries
func TestR3PhaseInvestmentBounds(t *testing.T) {
	pol := ConfigLegacyFullPolicy()
	pol.PhaseInvestmentSchedule = true
	pol.InvestmentFadeStart = 12
	pol.InvestmentFadeEnd = 45

	s := mapped(t, "0")
	p := &s.Players[0]

	p.TurnsTaken = 5
	pOpening := strategyDecisionPolicy(s, 0, pol)
	if math.Abs(pOpening.Development-pol.Development) > 1e-4 {
		t.Fatalf("expected development unscaled before fade start, got %v vs %v", pOpening.Development, pol.Development)
	}

	p.TurnsTaken = 28
	pMid := strategyDecisionPolicy(s, 0, pol)
	if pMid.Development >= pol.Development || pMid.Development <= pol.Development*0.25 {
		t.Fatalf("expected midgame development between full and floor, got %v", pMid.Development)
	}

	p.TurnsTaken = 50
	pEnd := strategyDecisionPolicy(s, 0, pol)
	if math.Abs(pEnd.Development-pol.Development*0.25) > 1e-4 {
		t.Fatalf("expected floor development 0.25 after fade end, got %v vs %v", pEnd.Development, pol.Development*0.25)
	}
}

// 5. Gate 1: Test continuation stays within same action and public frames
func TestR3ContinuationStackSafety(t *testing.T) {
	s := mapped(t, "0")
	s.Projects = nil
	p := &s.Players[0]
	p.Workers, p.Available, p.Money, p.X, p.Reputation = 4, 4, 0, 4, 0
	p.Partners = nil
	p.Universities = nil
	setActionSlotR3(p, "association", 5, true)
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "association", Boost: 4, ConfirmTurn: true})

	m, v, err := stableStrategyModel(s, 0)
	if err != nil {
		t.Fatal(err)
	}

	pol := ConfigLegacyCorePolicy()
	greedy := strategySameActionOpportunityWithPolicy(m, v, 0, 2, pol)
	if greedy < 0 {
		t.Fatal("negative continuation value", greedy)
	}

	m.Resolution.Input = &EffectInput{Kind: "hunter", Count: 3}
	m.Pending = []Choice{{Player: 0, Kind: "effectInput", Count: 1}}
	if val := strategySameActionOpportunityWithPolicy(m, v, 0, 2, pol); val != 0 {
		t.Fatal("continuation should not cross unknown reveal", val)
	}
}

// 6. Gate 1: Test hidden information invariance: score and rank identical across private state perturbation
func TestR3HiddenInformationInvarianceScoreAndRank(t *testing.T) {
	s := mapped(t, "0")
	p := &s.Players[0]
	p.Money = 50
	p.X = 1
	p.Hand = []string{"401"}

	adv1, _, err := CandidateStrategyAdviceDetailed(s, 0, 3, ConfigLegacyFullPolicy())
	if err != nil {
		t.Fatal(err)
	}

	sPerturbed := Clone(s)
	sPerturbed.Deck = append([]string{"999", "998"}, sPerturbed.Deck...)
	sPerturbed.Players[1].Hand = []string{"997"}

	adv2, _, err := CandidateStrategyAdviceDetailed(sPerturbed, 0, 3, ConfigLegacyFullPolicy())
	if err != nil {
		t.Fatal(err)
	}

	if len(adv1.Recommendations) != len(adv2.Recommendations) {
		t.Fatalf("recommendation count mismatch: %d vs %d", len(adv1.Recommendations), len(adv2.Recommendations))
	}
	for i := range adv1.Recommendations {
		r1 := adv1.Recommendations[i]
		r2 := adv2.Recommendations[i]
		if math.Abs(r1.Score-r2.Score) > 1e-4 {
			t.Fatalf("rec %d score changed across hidden info perturbation: %f vs %f", i, r1.Score, r2.Score)
		}
		if !reflect.DeepEqual(r1.Command, r2.Command) {
			t.Fatalf("command mismatch at %d: %+v vs %+v", i, r1.Command, r2.Command)
		}
	}
}

// 7. Gate 1: Test state and cache independence (invalid command rejection leaves state unmodified)
func TestR3InvalidCommandRejectionLeavesStateUnmodified(t *testing.T) {
	s := mapped(t, "0")
	hashBefore := testHashR3(s)

	invalidCmd := Command{Kind: "action", Player: 0, Action: "animals", Mode: "invalid_mode"}
	_, err := Apply(s, invalidCmd)
	if err == nil {
		t.Fatal("expected error on invalid command")
	}

	hashAfter := testHashR3(s)
	if hashBefore != hashAfter {
		t.Fatalf("state mutated after rejected command: %s vs %s", hashBefore, hashAfter)
	}
}

// 8. Gate 1 & Gate 2: Test score and rank parity between released-control and StableStrategyAdviceDetailed
func TestR3ScoreAndRankParityFeaturesOff(t *testing.T) {
	for _, m := range []string{"0", "1", "2", "11"} {
		s := mapped(t, m)
		ctrlPol := ConfigReleasedControlPolicy()

		candAdvice, _, errCand := CandidateStrategyAdviceDetailed(s, 0, 3, ctrlPol)
		if errCand != nil {
			t.Fatalf("Map %s: cand error: %v", m, errCand)
		}

		stableAdvice, _, errStable := StableStrategyAdviceDetailed(s, 0, 3)
		if errStable != nil {
			t.Fatalf("Map %s: stable error: %v", m, errStable)
		}

		if len(candAdvice.Recommendations) != len(stableAdvice.Recommendations) {
			t.Fatalf("Map %s: count mismatch: cand=%d, stable=%d", m, len(candAdvice.Recommendations), len(stableAdvice.Recommendations))
		}

		for i := range candAdvice.Recommendations {
			c := candAdvice.Recommendations[i]
			st := stableAdvice.Recommendations[i]
			if math.Abs(c.Score-st.Score) > 1e-9 {
				t.Fatalf("Map %s: rec %d score mismatch: cand=%v, stable=%v", m, i, c.Score, st.Score)
			}
			if !reflect.DeepEqual(c.Command, st.Command) {
				t.Fatalf("Map %s: rec %d command mismatch: cand=%+v, stable=%+v", m, i, c.Command, st.Command)
			}
		}
	}
}
