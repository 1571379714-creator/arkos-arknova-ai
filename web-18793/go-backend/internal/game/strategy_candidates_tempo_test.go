package game

import "testing"

// Candidate coverage is checked against the real reducer rather than an
// expected heuristic ranking, which may change independently.
func requireStrategyCandidate(t *testing.T, s *State, match func(Command) bool) Command {
	t.Helper()
	for _, command := range strategyCandidates(s, 0) {
		if match(command) {
			if _, err := Apply(s, command); err == nil {
				return command
			}
		}
	}
	t.Fatal("no legal matching strategy candidate")
	return Command{}
}

func TestStrategyCandidateBoostThroughFive(t *testing.T) {
	s := supportScene(t)
	setAction(&s.Players[0], "association", 1, false)
	s.Players[0].X = 5
	for _, boost := range []int{4, 5} {
		requireStrategyCandidate(t, s, func(c Command) bool {
			return c.Action == "association" && c.Boost == boost && len(c.Tasks) == 1 && c.Tasks[0].Kind == "project"
		})
	}
	for _, c := range strategyCandidates(s, 0) {
		if c.Boost > 5 {
			t.Fatal("strategy exceeded the rule's boost limit")
		}
	}
}

func TestStrategyCandidateMarineExtraBuilding(t *testing.T) {
	for _, variant := range []int{1, 2} {
		s := marineBuildScene(t, variant, 1, false)
		s = applyOK(t, s, Command{Kind: "action", Action: "build"})
		kind := "pavilion"
		if variant == 2 {
			kind = "kiosk"
		}
		requireStrategyCandidate(t, s, func(c Command) bool {
			return c.Choice == "extraBuilding" && len(c.Buildings) == 1 && c.Buildings[0].Kind == kind
		})
	}
}

func TestStrategyCandidateLegalAnimalUniversity(t *testing.T) {
	s := associationTwoScene(t, 4, false)
	requireStrategyCandidate(t, s, func(c Command) bool {
		return c.Action == "association" && len(c.Tasks) == 1 && c.Tasks[0].Target == "animal:bird"
	})
	s.Players[0].Universities = []string{"animal:primate"}
	for _, c := range strategyCandidates(s, 0) {
		if len(c.Tasks) == 1 && c.Tasks[0].Target == "animal:bird" {
			t.Fatal("strategy offered a second animal university without supply privilege")
		}
	}
}

func TestStrategyCandidateProjectSubstitution(t *testing.T) {
	s := supportScene(t)
	p := &s.Players[0]
	p.Played = append(p.Played, "215", "218")
	p.CardTokens = map[string]int{"215": 1, "218": 1}
	p.BonusTiles = []string{"base_project_requirement_icon_1"}
	requireStrategyCandidate(t, s, func(c Command) bool {
		return c.Action == "association" && len(c.Tasks) == 1 && c.Tasks[0].Target == "110" && c.Tasks[0].Tier == 1 && (c.UseBonus != "" || len(c.SpendCardTokens) > 0)
	})
	p.UsedBonusTiles = append([]string{}, p.BonusTiles...)
	p.CardTokens["215"], p.CardTokens["218"] = 0, 0
	for _, c := range strategyCandidates(s, 0) {
		if len(c.Tasks) == 1 && c.Tasks[0].Target == "110" && c.Tasks[0].Tier == 1 {
			t.Fatal("strategy spent exhausted project substitutions")
		}
	}
}

func TestStrategyCandidateExtraWorkers(t *testing.T) {
	s := associationTwoScene(t, 1, true)
	requireStrategyCandidate(t, s, func(c Command) bool {
		return c.Action == "association" && c.Boost == 0 && len(c.Tasks) == 1 && c.Tasks[0].Target == "science" && c.Tasks[0].ExtraWorkers == 2
	})
	s = associationTwoScene(t, 1, false)
	for _, c := range strategyCandidates(s, 0) {
		if len(c.Tasks) == 1 && c.Tasks[0].ExtraWorkers > 0 {
			t.Fatal("Association I offered extra-worker reduction")
		}
	}
}
