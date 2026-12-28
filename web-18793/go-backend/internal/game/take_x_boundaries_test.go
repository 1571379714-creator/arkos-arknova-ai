package game

import (
	"reflect"
	"testing"
)

// Official base rules p18: any slot, either face. Slot one keeps its order.
func TestTakeXAllPositionsBothFacesAndCap(t *testing.T) {
	for _, kind := range []string{"animals", "build", "cards", "association", "sponsors"} {
		for _, up := range []bool{false, true} {
			for slot := 1; slot <= 5; slot++ {
				s := ready(t, 2, 88)
				setAction(&s.Players[0], kind, slot, up)
				s.Players[0].X = 4
				before := append([]ActionCard{}, s.Players[0].Actions...)
				rejectUnchanged(t, s, Command{Kind: "action", Action: kind, Mode: "x", Boost: 1})
				s = applyOK(t, s, Command{Kind: "action", Action: kind, Mode: "x"})
				want := append([]ActionCard{before[slot-1]}, before[:slot-1]...)
				want = append(want, before[slot:]...)
				if !reflect.DeepEqual(s.Players[0].Actions, want) || s.Players[0].X != 5 || s.Break != 0 || s.Turn != 1 {
					t.Fatal("wrong X alternative", kind, slot, up)
				}
				s.Active = 0
				rejectUnchanged(t, s, Command{Kind: "action", Action: kind, Mode: "x"})
			}
		}
	}
}

func TestTakeXMultiplierCannotMixBoostOrExceedCap(t *testing.T) {
	s := sponsorScene(t)
	setAction(&s.Players[0], "sponsors", 1, false)
	s.Players[0].X = 3
	s.Players[0].Multipliers = map[string]int{"sponsors": 2}
	money := s.Players[0].Money
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors", Mode: "x"})
	s = restoreAssociationState(t, s)
	rejectUnchanged(t, s, Command{Kind: "choice", Mode: "money"})
	rejectUnchanged(t, s, Command{Kind: "choice", Mode: "x", Boost: 1})
	s = applyOK(t, s, Command{Kind: "choice", Mode: "x"})
	rejectUnchanged(t, s, Command{Kind: "choice", Mode: "x"})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "finish"})
	if s.Players[0].X != 5 || s.Players[0].Money != money || s.Players[0].Multipliers["sponsors"] != 1 || s.Turn != 1 || s.Break != 0 {
		t.Fatal("repeat X consumed unused multiplier, ran income, or exceeded cap")
	}
}
