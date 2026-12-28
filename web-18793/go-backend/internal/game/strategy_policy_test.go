package game

import (
	"math"
	"reflect"
	"testing"
)

func TestStrategyPolicyLearnedVisibleInformationAndPurity(t *testing.T) {
	policy := StrategyPolicy{Name: "synthetic-learned-test", Progress: 1.4, Money: .7, Income: .9, Reputation: .8, X: .6, Development: 1.2, Hand: .85, Housing: .75, Project: 1.35, Sponsor: 1.1, Continuation: 1.25, Planning: .5}
	before := policy
	testStrategyVisibleInformationAndPurity(t,
		func(s *State, who, limit int) (Advice, error) { return StrategyPolicyAdvice(s, who, limit, policy) },
		func(s *State, who int, command Command) (StrategyRecommendation, error) {
			return evaluateStrategyCommand(s, who, command, func(model *State, view View, c Command) (StrategyRecommendation, error) {
				return strategyEvaluateWithPolicy(model, view, c, policy)
			})
		})
	if policy != before {
		t.Fatal("policy evaluation mutated the caller's weights")
	}
}

func TestStrategyPolicyRejectsNonFiniteAndOutOfBoundsWeights(t *testing.T) {
	s := mapped(t, "0")
	baseline := BaselineStrategyPolicy()
	// Only the twelve numeric evaluation weights share these bounds.
	for _, field := range []string{"Progress", "Money", "Income", "Reputation", "X", "Development", "Hand", "Housing", "Project", "Sponsor", "Continuation", "Planning"} {
		invalid := []float64{math.NaN(), math.Inf(1), math.Inf(-1), 0, .099, 4.001}
		if field == "Planning" {
			invalid = []float64{math.NaN(), math.Inf(1), math.Inf(-1), -.001, 4.001}
		}
		for _, value := range invalid {
			policy := baseline
			reflect.ValueOf(&policy).Elem().FieldByName(field).SetFloat(value)
			if policy.Validate() == nil {
				t.Fatalf("accepted invalid %s weight %v", field, value)
			}
			if _, err := StrategyPolicyAdvice(s, 0, 3, policy); err == nil {
				t.Fatalf("advice accepted invalid %s weight %v", field, value)
			}
		}
		for _, value := range []float64{.1, 4} {
			policy := baseline
			reflect.ValueOf(&policy).Elem().FieldByName(field).SetFloat(value)
			if err := policy.Validate(); err != nil {
				t.Fatalf("rejected legal boundary %s=%v: %v", field, value, err)
			}
		}
	}
}

func TestStrategyPolicyBaselineMatchesOriginalAdvice(t *testing.T) {
	s := mapped(t, "0")
	original, err := StrategyBaselineAdvice(s, 0, 12)
	if err != nil {
		t.Fatal(err)
	}
	policy, err := StrategyPolicyAdvice(s, 0, 12, BaselineStrategyPolicy())
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(original, policy) {
		t.Fatal("baseline weights changed original baseline advice")
	}
}
