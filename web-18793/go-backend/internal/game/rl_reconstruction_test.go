//go:build rlbridge

package game

import (
	"encoding/json"
	"reflect"
	"testing"
)

func TestRLReconstructionPreservesAtomicSwapsAndAllLengths(t *testing.T) {
	s := reconstructionScene(t)
	for _, ids := range [][]int{{1}, {1, 2}, {1, 2, 3}} {
		if !rlRelocationCompletable(s, 0, ids, nil) {
			t.Fatal("legal length omitted", ids)
		}
	}
	// Independently enumerate a finite rule domain: every ordered pair of
	// different tiles and every pair of their three occupied cells. Compare the
	// rule's full atomic command against draft completion existence.
	for _, a := range []int{1, 2, 3} {
		for _, b := range []int{1, 2, 3} {
			if a == b {
				continue
			}
			for _, x := range []Hex{{0, 2}, {1, 2}, {2, 2}} {
				for _, y := range []Hex{{0, 2}, {1, 2}, {2, 2}} {
					moves := []Relocation{{Building: a, Cells: []Hex{x}}, {Building: b, Cells: []Hex{y}}}
					_, err := Apply(s, Command{Kind: "choice", Choice: "relocate", Relocations: moves})
					got := rlRelocationCompletable(s, 0, []int{a, b}, moves)
					if got != (err == nil) {
						t.Fatal("draft/reducer disagreement", moves, err)
					}
				}
			}
		}
	}
	swap := []Relocation{{Building: 1, Cells: []Hex{{1, 2}}}, {Building: 2, Cells: []Hex{{0, 2}}}}
	if !rlRelocationCompletable(s, 0, []int{1, 2}, swap[:1]) {
		t.Fatal("prefix wrongly rejected simultaneous swap")
	}
	d, e := RLReconstructionParameters(s, &RLRelocationDraft{Stage: "placements", Buildings: []int{1, 2}, Relocations: swap[:1]})
	if e != nil {
		t.Fatal(e)
	}
	found := false
	for _, c := range d.Candidates {
		if reflect.DeepEqual(c.Relocations, swap[1:]) {
			found = true
		}
		if !rlRelocationCompletable(s, 0, []int{1, 2}, append(swap[:1:1], c.Relocations...)) {
			t.Fatal("incompletable position exposed")
		}
	}
	if !found {
		t.Fatal("atomic swap missing")
	}
	if rlRelocationCompletable(s, 0, []int{1, 1}, nil) || rlRelocationCompletable(s, 0, []int{999}, nil) {
		t.Fatal("invalid selection exposed")
	}
}

func TestRLReconstructionSkipAndHiddenInvariance(t *testing.T) {
	s := reconstructionScene(t)
	before, _ := json.Marshal(s)
	d, e := RLReconstructionParameters(s, nil)
	if e != nil {
		t.Fatal(e)
	}
	skip := false
	for _, c := range d.Candidates {
		if c.Choice == "skip" {
			skip = true
			if _, e := Apply(s, c); e != nil {
				t.Fatal(e)
			}
		}
		if c.Choice == "remove" {
			t.Fatal("obsolete grammar remains")
		}
	}
	if !skip {
		t.Fatal("skip omitted")
	}
	other := Clone(s)
	other.Seed = 93812
	for i := range other.Players[1].Hand {
		other.Players[1].Hand[i] = "401"
	}
	for i := range other.Players[1].Objectives {
		other.Players[1].Objectives[i] = "001"
	}
	for i, j := 0, len(other.Deck)-1; i < j; i, j = i+1, j-1 {
		other.Deck[i], other.Deck[j] = other.Deck[j], other.Deck[i]
	}
	x, e := RLReconstructionParameters(other, nil)
	if e != nil {
		t.Fatal(e)
	}
	a, _ := json.Marshal(d)
	b, _ := json.Marshal(x)
	if string(a) != string(b) {
		t.Fatal("private state affected parameter choices")
	}
	after, _ := json.Marshal(s)
	if string(before) != string(after) {
		t.Fatal("parameter enumeration mutated state")
	}
}
