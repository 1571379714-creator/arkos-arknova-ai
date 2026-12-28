package game

import "testing"

func TestMarineAnimalsThreeFirstOnlyAndNoNegativePrice(t *testing.T) {
	for _, freeFirst := range []bool{false, true} {
		s := marineAnimalsScene(t, 3, 5, false, "405", "419")
		if freeFirst {
			s.Players[0].Discount = 10
		}
		before := s.Players[0].Money
		d1, _ := s.definition("405")
		d2, _ := s.definition("419")
		s = applyOK(t, s, Command{Kind: "action", Action: "animals", Cards: []string{"405"}, Enclosures: []int{1}})
		s = resolveGains(t, s)
		firstCost := max(0, d1.Animal.Cost-s.Players[0].Discount-2)
		if s.Players[0].Money != before-firstCost {
			t.Fatal("first animal price")
		}
		s = applyOK(t, s, Command{Kind: "choice", Cards: []string{"419"}, Enclosures: []int{2}})
		if s.Players[0].Money != before-firstCost-max(0, d2.Animal.Cost-s.Players[0].Discount) {
			t.Fatal("first discount carried to second animal")
		}
	}
}

func TestMarineAnimalsThreeRepeatsResetDiscountAndIllegalChoiceDoesNotSpendIt(t *testing.T) {
	s := marineAnimalsScene(t, 3, 2, false, "486", "405")
	s.Players[0].Multipliers = map[string]int{"animals": 1}
	before := s.Players[0].Money
	s = applyOK(t, s, Command{Kind: "action", Action: "animals"})
	rejectUnchanged(t, s, Command{Kind: "choice", Cards: []string{"486"}, Enclosures: []int{999}})
	s = applyOK(t, s, Command{Kind: "choice", Cards: []string{"486"}, Enclosures: []int{1}})
	s = resolveGains(t, s)
	s = applyOK(t, s, Command{Kind: "choice"})
	s = applyOK(t, s, Command{Kind: "choice", Cards: []string{"405"}, Enclosures: []int{2}})
	d1, _ := s.definition("486")
	d2, _ := s.definition("405")
	if s.Players[0].Money != before-d1.Animal.Cost-d2.Animal.Cost+4 {
		t.Fatal("repeat did not renew the first-animal discount")
	}
}

func TestMarineAnimalsThreeUpgradedOptionalPaymentAndTakeX(t *testing.T) {
	s := marineAnimalsScene(t, 3, 3, true, "405")
	s = applyOK(t, s, Command{Kind: "action", Action: "animals"})
	if s.Pending[0].Kind != "animalNext" {
		t.Fatal("upgraded admission must remain available")
	}
	s = marineAnimalsScene(t, 3, 3, true, "405")
	before := s.Players[0].Money
	s = applyOK(t, s, Command{Kind: "action", Action: "animals", Mode: "x"})
	if s.Players[0].Money != before || s.Players[0].X != 1 {
		t.Fatal("taking X applied card text")
	}
}
