//go:build rlbridge

package game

import "encoding/json"

func rlHasUnadmittedAnimal(s *State) bool {
	if r := s.Resolution; r != nil && r.Action == "animals" && r.Played == 0 {
		return true
	}
	for _, r := range s.ResolutionStack {
		if r.Action == "animals" && r.Played == 0 {
			return true
		}
	}
	return false
}

// A public pre-admission choice must have a forward continuation. This is
// parameter completion, not profitability filtering. Stop at an information
// reveal: unknown future cards cannot decide today's candidate admission.
// Such reveal branches remain experimental and may still fail later; the
// coverage gate is intentionally retained for them.
func rlAnimalPrefixCompletable(s *State, who int, seen map[string]bool) bool {
	r := s.Resolution
	if r == nil {
		return false
	}
	if !rlHasUnadmittedAnimal(s) {
		return true
	}
	raw, _ := json.Marshal(s)
	key := string(raw)
	if seen[key] {
		return false
	}
	seen[key] = true
	if len(s.Pending) == 0 {
		return false
	}
	for _, c := range rlCandidates(s, who) {
		next, e := Apply(s, c)
		if e != nil {
			continue
		}
		if next.Players[who].TurnsTaken > s.Players[who].TurnsTaken {
			return true
		}
		if InformationBoundary(s, next) != "" {
			return true
		}
		if rlAnimalPrefixCompletable(next, who, seen) {
			return true
		}
	}
	return false
}

func rlCheckAnimalPrefix(before, after *State, c Command, who int) bool {
	opening := c.Kind == "action" && c.Action == "animals" && c.Mode != "x"
	opening = opening || rlHasUnadmittedAnimal(after) && !rlHasUnadmittedAnimal(before)
	if !opening && !rlHasUnadmittedAnimal(before) {
		return true
	}
	if after.Players[who].TurnsTaken > before.Players[who].TurnsTaken {
		return true
	}
	if InformationBoundary(before, after) != "" {
		return true
	}
	return rlAnimalPrefixCompletable(after, who, map[string]bool{})
}
