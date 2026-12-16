package p21a

import (
	"arknova.training/internal/game"
	"strings"
)

type ActionDraftEvaluator struct {
	weights *ModelWeightsP21A
}

func NewActionDraftEvaluator(mw *ModelWeightsP21A) *ActionDraftEvaluator {
	return &ActionDraftEvaluator{weights: mw}
}

// ScoreCard computes value of a variant action card
func (ade *ActionDraftEvaluator) ScoreCard(cardID string, st *game.State, who int, round int) float64 {
	kind, _, _ := strings.Cut(cardID, "_")

	baseScores := map[string]float64{
		"animals":     9.4,
		"association": 9.2,
		"cards":       8.8,
		"build":       8.2,
		"sponsors":    7.8,
	}

	score := baseScores[kind]

	// Map synergy
	p := &st.Players[who]
	mapID := p.MapID
	if (mapID == "0" || mapID == "A" || mapID == "1" || mapID == "2") && (kind == "association" || kind == "animals") {
		score += 1.2
	}

	// Hand synergy
	if kind == "animals" {
		animalCount := 0
		for _, c := range p.Hand {
			if strings.HasPrefix(c, "A") {
				animalCount++
			}
		}
		if animalCount >= 2 {
			score += 1.5
		}
	}

	// Round-specific adjustments
	if round == 1 {
		// Round 1 prioritizes core engine starters
		if cardID == "association_2" || cardID == "animals_1" {
			score += 2.0
		}
	} else if round == 2 {
		// Round 2 prioritizes complementary cards
		if cardID == "cards_1" || cardID == "build_1" {
			score += 1.5
		}
	} else if round == 3 {
		// Round 3 optimizes endgame tempo
		if cardID == "association_1" || cardID == "animals_2" {
			score += 1.8
		}
	}

	return score
}

// SelectPick chooses the best card in Round 1 and Round 2
func (ade *ActionDraftEvaluator) SelectPick(packet []string, st *game.State, who int, round int) string {
	if len(packet) == 0 {
		return ""
	}
	bestCard := packet[0]
	bestScore := -999.0

	for _, c := range packet {
		s := ade.ScoreCard(c, st, who, round)
		if s > bestScore {
			bestScore = s
			bestCard = c
		}
	}
	return bestCard
}

// SelectFinal chooses 2 cards with distinct categories in Round 3
func (ade *ActionDraftEvaluator) SelectFinal(available []string, required []string, st *game.State, who int) []string {
	if len(available) < 2 {
		return available
	}

	var bestPair []string
	bestScore := -999.0

	for i := 0; i < len(available); i++ {
		first := available[i]
		firstKind, _, _ := strings.Cut(first, "_")

		for j := i + 1; j < len(available); j++ {
			second := available[j]
			secondKind, _, _ := strings.Cut(second, "_")

			if firstKind == secondKind {
				continue
			}

			pair := []string{first, second}

			// Must include required card if any
			if len(required) > 0 {
				hasReq := false
				for _, r := range required {
					if first == r || second == r {
						hasReq = true
						break
					}
				}
				if !hasReq {
					continue
				}
			}

			pairScore := ade.ScoreCard(first, st, who, 3) + ade.ScoreCard(second, st, who, 3)
			if pairScore > bestScore {
				bestScore = pairScore
				bestPair = pair
			}
		}
	}

	if len(bestPair) == 2 {
		return bestPair
	}

	// Fallback to first valid distinct pair
	for i := 0; i < len(available); i++ {
		first := available[i]
		firstKind, _, _ := strings.Cut(first, "_")
		for j := i + 1; j < len(available); j++ {
			second := available[j]
			secondKind, _, _ := strings.Cut(second, "_")
			if firstKind != secondKind {
				return []string{first, second}
			}
		}
	}

	return available[:2]
}
