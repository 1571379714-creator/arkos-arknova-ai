package game

import (
	"encoding/json"
	"os"
	"reflect"
	"testing"
)

func speedScene(b testing.TB) *State {
	b.Helper()
	s, err := NewConfigured([]string{"甲", "乙"}, 391, GameOptions{Maps: []string{"0", "0"}})
	if err != nil {
		b.Fatal(err)
	}
	s.Phase = "playing"
	s.Pending = nil
	s.Display = []string{"405", "420", "422"}
	p := &s.Players[0]
	p.Hand = []string{"401", "403", "409", "407"}
	p.Money = 60
	p.Partners = []string{"africa", "asia"}
	setAction(p, "animals", 2, true)
	setAction(p, "build", 5, true)
	p.Enclosures = nil
	return s
}

func BenchmarkStrategyAdviceSpeed(b *testing.B) {
	s := speedScene(b)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		resetPlacementCache()
		if _, err := StrategyPolicyAdvice(s, 0, 12, ReleasedStrategyPolicy()); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkStateCloneSpeed(b *testing.B) {
	s := speedScene(b)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = Clone(s)
	}
}

func TestStrategySpeedGolden(t *testing.T) {
	s := speedScene(t)
	a, err := StrategyPolicyAdvice(s, 0, 12, ReleasedStrategyPolicy())
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile("testdata/strategy_speed_golden.json")
	if err != nil {
		t.Fatal(err)
	}
	var want Advice
	if err = json.Unmarshal(raw, &want); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(a, want) {
		t.Fatal("recommendations, scores or explanations differ from frozen original")
	}
}
