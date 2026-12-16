package game

import "fmt"

// TerminalRewards consumes settled scores, never estimates an unfinished game.
// Rulebook v1.2 p19: equal points compare supported conservation projects;
// remaining ties share victory. Shared top players get 0 in the RL tie scheme.
// The support history survives displacement of public project cards.
func (s *State) TerminalRewards() ([]int, error) {
	if s.Phase != "ended" || len(s.Players) < 2 {
		return nil, fmt.Errorf("terminal multiplayer state required")
	}
	bestScore, bestProjects := s.Players[0].Score, len(s.Players[0].Supports)
	for _, p := range s.Players {
		if p.Score > bestScore || p.Score == bestScore && len(p.Supports) > bestProjects {
			bestScore = p.Score
			bestProjects = len(p.Supports)
		}
	}
	winners := 0
	for _, p := range s.Players {
		if p.Score == bestScore && len(p.Supports) == bestProjects {
			winners++
		}
	}
	rewards := make([]int, len(s.Players))
	for i, p := range s.Players {
		rewards[i] = -1
		if p.Score == bestScore && len(p.Supports) == bestProjects {
			rewards[i] = 0
			if winners == 1 {
				rewards[i] = 1
			}
		}
	}
	return rewards, nil
}
