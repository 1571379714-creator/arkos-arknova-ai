package game

import "testing"

func TestStrategyPartnerChoicePricesFutureHandDiscount(t *testing.T) {
	s := strategySynergyScene(t, "401")
	setAction(&s.Players[0], "association", 3, false)
	policy := BaselineStrategyPolicy()
	policy.Planning = .5
	evaluate := func(continent string, p StrategyPolicy) StrategyRecommendation {
		t.Helper()
		command := Command{Kind: "action", Player: 0, Action: "association", Tasks: []Task{{Kind: "partner", Target: continent}}, ConfirmTurn: true}
		result, err := evaluateStrategyCommand(s, 0, command, func(m *State, v View, c Command) (StrategyRecommendation, error) {
			return strategyEvaluateWithPolicy(m, v, c, p)
		})
		if err != nil {
			t.Fatal(err)
		}
		return result
	}
	africa, asia := evaluate("africa", policy), evaluate("asia", policy)
	controlAfrica, controlAsia := evaluate("africa", BaselineStrategyPolicy()), evaluate("asia", BaselineStrategyPolicy())
	if africa.Score-asia.Score <= controlAfrica.Score-controlAsia.Score {
		t.Fatalf("future printed discount did not distinguish partner tasks: learned %.2f/%.2f control %.2f/%.2f", africa.Score, asia.Score, controlAfrica.Score, controlAsia.Score)
	}
	if len(africa.Reasons) <= len(controlAfrica.Reasons) {
		t.Fatal("partner advice omitted the concrete future plan")
	}
}
