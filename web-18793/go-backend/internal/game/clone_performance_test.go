package game

import (
	"encoding/json"
	"testing"
)

func cloneJSONReference(s *State) *State {
	b, _ := json.Marshal(s)
	var c State
	_ = json.Unmarshal(b, &c)
	return &c
}

func clonePerformanceFixture(tb testing.TB) *State {
	tb.Helper()
	s, err := NewConfigured([]string{"甲", "乙"}, 391, GameOptions{Maps: []string{"0", "0"}})
	if err != nil {
		tb.Fatal(err)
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

var cloneBenchmarkResult *State
var cloneAdviceBenchmarkResult Advice

func BenchmarkCloneSameInput(b *testing.B) {
	s := clonePerformanceFixture(b)
	for _, impl := range []struct {
		name  string
		clone func(*State) *State
	}{{"json", cloneJSONReference}, {"current", Clone}} {
		b.Run(impl.name, func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				cloneBenchmarkResult = impl.clone(s)
			}
		})
	}
}

func BenchmarkStrategyAdviceSameInput(b *testing.B) {
	s := clonePerformanceFixture(b)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		a, err := StrategyAdvice(s, 0, 3)
		if err != nil {
			b.Fatal(err)
		}
		cloneAdviceBenchmarkResult = a
	}
}
