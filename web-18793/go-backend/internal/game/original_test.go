package game

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"
)

func TestOriginalCardIdentitiesAndNoSubstitutes(t *testing.T) {
	l, err := OriginalLibraryData()
	if err != nil {
		t.Fatal(err)
	}
	seen := map[string]bool{}
	for _, c := range append(l.Cards, l.Actions...) {
		if c.Key == "" || seen[c.Key] {
			t.Fatalf("bad identity %s", c.Key)
		}
		seen[c.Key] = true
		if strings.HasPrefix(c.ID, "T") {
			t.Fatalf("invented card in original library: %s", c.ID)
		}
		if len(c.Facts) == 0 {
			t.Fatalf("missing mechanics for %s", c.Key)
		}
	}
	base, err := OriginalDeck("base")
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range base {
		if c.Set != "base" {
			t.Fatal("marine card entered base deck")
		}
	}
	if _, err = OriginalDeck("made-up"); err == nil {
		t.Fatal("unknown ruleset accepted")
	}
}
func TestIllegalOriginalAdmissionIsAtomicAndCertificationRemainsSeparate(t *testing.T) {
	s := ready(t, 2, 19)
	s.Players[0].Hand = []string{"475"}
	setAction(&s.Players[0], "animals", 2, false)
	before, _ := json.Marshal(s)
	_, err := Apply(s, Command{Kind: "action", Player: 0, Action: "animals", Cards: []string{"475"}})
	if err == nil {
		t.Fatal("hypnosis support must not bypass the animal's missing enclosure or requirements")
	}
	after, _ := json.Marshal(s)
	if string(before) != string(after) {
		t.Fatal("failed card mutated state")
	}
	if err := RequireVerified("marine:sponsor:265"); err == nil {
		t.Fatal("unverified expansion effect accepted")
	}
}
func TestExactTransportReplayWithOriginalDeck(t *testing.T) {
	first := ready(t, 2, 991)
	replayed := ready(t, 2, 991)
	commands := []Command{{Kind: "action", Player: 0, Action: "build", Mode: "x"}, {Kind: "action", Player: 1, Action: "association", Mode: "x"}}
	for _, c := range commands {
		var e error
		first, e = Apply(first, c)
		if e != nil {
			t.Fatal(e)
		}
		b, _ := json.Marshal(c)
		var restored Command
		if e = json.Unmarshal(b, &restored); e != nil {
			t.Fatal(e)
		}
		replayed, e = Apply(replayed, restored)
		if e != nil {
			t.Fatal(e)
		}
	}
	if !reflect.DeepEqual(first, replayed) {
		t.Fatal("identical original deck + event log changed state")
	}
}
func TestAuditDoesNotConfuseFactsWithWorkingRules(t *testing.T) {
	for _, set := range []string{"base", "marine"} {
		a, e := AuditRuleset(set)
		if e != nil {
			t.Fatal(e)
		}
		if a.Ready || a.VerifiedCount != 0 || len(a.Blockers) == 0 {
			t.Fatal("unimplemented rules advertised as ready")
		}
	}
	if CompetitiveReady() {
		t.Fatal("formal training was opened without complete verification")
	}
}
