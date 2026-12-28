package game

import (
	"encoding/json"
	"fmt"
	"reflect"
	"slices"
	"strings"
	"testing"
)

func draftScene(t *testing.T, count int, seed uint64) *State {
	t.Helper()
	names, maps := []string{}, []string{}
	for i := 0; i < count; i++ {
		names = append(names, fmt.Sprintf("园长%d", i+1))
		maps = append(maps, "0")
	}
	o := matchOptions()
	o.Ruleset = "marine"
	o.ActionCards = "draft"
	o.Maps = maps
	s, err := NewConfigured(names, seed, o)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func draftFinalSelection(t *testing.T, d *ActionDraft, who int) []string {
	t.Helper()
	for i, a := range d.Kept[who] {
		first, _ := actionDraftCard(a)
		for _, b := range d.Kept[who][i+1:] {
			second, _ := actionDraftCard(b)
			selected := []string{a, b}
			if first.Kind == second.Kind {
				continue
			}
			if len(d.Required[who]) > 0 && !contains(selected, d.Required[who][0]) {
				continue
			}
			return selected
		}
	}
	t.Fatal("no legal final selection")
	return nil
}

func draftPrivacy(t *testing.T, s *State) {
	t.Helper()
	for viewer := -1; viewer < len(s.Players); viewer++ {
		v := s.Project(viewer)
		if len(v.Display) != 0 {
			t.Fatal("display revealed during action draft")
		}
		for _, p := range v.Players {
			if len(p.Hand) != 0 || len(p.Objectives) != 0 || len(p.Actions) != 0 {
				t.Fatal("personal setup revealed before draft ended")
			}
		}
		if viewer == -1 {
			if len(v.ActionDraft.Packet) > 0 || len(v.ActionDraft.Kept) > 0 || len(v.ActionDraft.Required) > 0 {
				t.Fatal("spectator received private draft cards")
			}
		} else {
			if !slices.Equal(v.ActionDraft.Packet, s.ActionDraft.Packets[viewer]) || !slices.Equal(v.ActionDraft.Kept, s.ActionDraft.Kept[viewer]) {
				t.Fatal("wrong private packet projection")
			}
		}
		wire, err := json.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		for _, key := range []string{`"packets":`, `"pool":`, `"final":`} {
			if strings.Contains(string(wire), key) {
				t.Fatal("private server draft state embedded in projection", key)
			}
		}
	}
}

func TestActionDraftTwoPassesSetupPrivacyAndReplayAllPlayerCounts(t *testing.T) {
	for _, count := range []int{2, 3, 4} {
		t.Run(fmt.Sprint(count), func(t *testing.T) {
			s := draftScene(t, count, uint64(9230+count))
			initial := Clone(s)
			commands := []Command{}
			if len(s.ActionDraft.Pool) != 20-count*3 {
				t.Fatal("wrong physical undealt pool")
			}
			initialIDs := map[string]bool{}
			for _, packet := range s.ActionDraft.Packets {
				for _, id := range packet {
					if initialIDs[id] {
						t.Fatal("duplicate dealt variant")
					}
					initialIDs[id] = true
				}
			}
			for round := 1; round <= 2; round++ {
				draftPrivacy(t, s)
				packets := make([][]string, count)
				for i := range packets {
					packets[i] = append([]string{}, s.ActionDraft.Packets[i]...)
				}
				for who := count - 1; who >= 0; who-- {
					c := Command{Kind: "actionDraft", Player: who, Cards: []string{packets[who][0]}}
					commands = append(commands, c)
					s = applyOK(t, s, c)
					if who > 0 && s.ActionDraft.Round != round {
						t.Fatal("passed before everyone submitted")
					}
				}
				for who, packet := range packets {
					receiver := (who + 1) % count
					if round == 1 && !slices.Equal(s.ActionDraft.Packets[receiver], packet[1:]) {
						t.Fatal("remaining two cards did not pass left")
					}
					if round == 2 && !contains(s.ActionDraft.Kept[receiver], packet[1]) {
						t.Fatal("last card did not pass left")
					}
				}
			}
			if s.ActionDraft.Round != 3 {
				t.Fatal("missing final selection")
			}
			for who := range s.Players {
				draftPrivacy(t, s)
				c := Command{Kind: "actionDraft", Player: who, Cards: draftFinalSelection(t, s.ActionDraft, who)}
				commands = append(commands, c)
				s = applyOK(t, s, c)
			}
			if s.Phase != "setup" || s.ActionDraft != nil || len(s.Pending) != count || len(s.Project(0).Display) != 0 {
				t.Fatal("draft did not enter private opening selection")
			}
			used := map[string]bool{}
			for who, p := range s.Players {
				if len(p.Hand) != 8 || len(p.Objectives) != 2 || len(p.Actions) != 5 || p.Actions[0].Kind != "animals" {
					t.Fatal("wrong personal setup")
				}
				categories := map[string]bool{}
				for _, a := range p.Actions {
					if a.Upgraded {
						t.Fatal("action started on II")
					}
					if a.Variant > 0 {
						id := fmt.Sprintf("%s_%d", a.Kind, a.Variant)
						if used[id] {
							t.Fatal("same physical variant used twice")
						}
						used[id] = true
						categories[a.Kind] = true
					}
				}
				if len(categories) != 2 {
					t.Fatal("must replace exactly two distinct categories")
				}
				v := s.Project(who)
				for other, q := range v.Players {
					if other != who && (len(q.Hand) > 0 || len(q.Objectives) > 0) {
						t.Fatal("opening cards leaked")
					}
				}
			}
			for who := range s.Players {
				c := Command{Kind: "choice", Player: who, Cards: append([]string{}, s.Players[who].Hand[:4]...)}
				commands = append(commands, c)
				s = applyOK(t, s, c)
			}
			if s.Phase != "playing" || len(s.Project(0).Display) != 6 || s.Turn != 0 {
				t.Fatal("initial display or turn ordering")
			}
			for _, c := range commands {
				initial = applyOK(t, initial, c)
			}
			if !reflect.DeepEqual(s, initial) {
				t.Fatal("draft and opening replay diverged")
			}
		})
	}
}

func TestActionDraftIllegalSelectionsAreAtomicAndSubmittedLocked(t *testing.T) {
	s := draftScene(t, 2, 98)
	for _, c := range []Command{{Kind: "action"}, {Kind: "choice", Cards: s.ActionDraft.Packets[0][:1]}, {Kind: "actionDraft", Cards: []string{"build_9"}}, {Kind: "actionDraft", Cards: s.ActionDraft.Packets[0][:2]}, {Kind: "actionDraft", Cards: s.ActionDraft.Packets[1][:1]}} {
		rejectUnchanged(t, s, c)
	}
	c := Command{Kind: "actionDraft", Cards: s.ActionDraft.Packets[0][:1]}
	s = applyOK(t, s, c)
	before := Clone(s)
	if _, err := Apply(s, c); err == nil || !reflect.DeepEqual(before, s) {
		t.Fatal("submitted pick was editable")
	}
	if RollbackBoundary(before, s, c) == "" {
		t.Fatal("draft allowed normal turn rollback")
	}
	for s.ActionDraft.Round < 3 {
		who := s.Pending[0].Player
		s = applyOK(t, s, Command{Kind: "actionDraft", Player: who, Cards: s.ActionDraft.Packets[who][:1]})
	}
	id := s.ActionDraft.Kept[0][0]
	before = Clone(s)
	if _, err := Apply(s, Command{Kind: "actionDraft", Cards: []string{id, id}}); err == nil || !reflect.DeepEqual(before, s) {
		t.Fatal("duplicate final selection accepted")
	}
}

func TestActionDraftSameCategoryFallbackUsesOnlySharedUndealtPool(t *testing.T) {
	s := draftScene(t, 3, 992)
	d := s.ActionDraft
	d.Round = 2
	d.Kept = [][]string{{"build_1"}, {"cards_1"}, {"animals_1"}}
	d.Packets = [][]string{{"build_2", "cards_3"}, {"cards_2", "animals_3"}, {"animals_2", "build_3"}}
	d.Submitted = []bool{false, false, false}
	d.Pool = nil
	dealt := map[string]bool{}
	for i := range d.Kept {
		for _, id := range append(append([]string{}, d.Kept[i]...), d.Packets[i]...) {
			dealt[id] = true
		}
	}
	for _, kind := range ActionKinds {
		for v := 1; v <= 4; v++ {
			id := fmt.Sprintf("%s_%d", kind, v)
			if !dealt[id] {
				d.Pool = append(d.Pool, id)
			}
		}
	}
	s.actionDraftPending()
	initial := Clone(s)
	commands := []Command{}
	for who := 0; who < 3; who++ {
		c := Command{Kind: "actionDraft", Player: who, Cards: s.ActionDraft.Packets[who][:1]}
		commands = append(commands, c)
		s = applyOK(t, s, c)
	}
	used := map[string]bool{}
	for who := range s.Players {
		if len(s.ActionDraft.Kept[who]) != 4 || len(s.ActionDraft.Required[who]) != 1 {
			t.Fatal("missing forced fallback")
		}
		id := s.ActionDraft.Required[who][0]
		if dealt[id] || used[id] || contains(s.ActionDraft.Pool, id) {
			t.Fatal("fallback reused dealt/other seat physical card")
		}
		used[id] = true
		before := Clone(s)
		if _, err := Apply(s, Command{Kind: "actionDraft", Player: who, Cards: s.ActionDraft.Kept[who][:2]}); err == nil || !reflect.DeepEqual(before, s) {
			t.Fatal("same category or omitted mandatory replacement accepted")
		}
		c := Command{Kind: "actionDraft", Player: who, Cards: draftFinalSelection(t, s.ActionDraft, who)}
		commands = append(commands, c)
		s = applyOK(t, s, c)
	}
	for _, c := range commands {
		initial = applyOK(t, initial, c)
	}
	if !reflect.DeepEqual(s, initial) {
		t.Fatal("fallback replay diverged")
	}
}

func TestActionDraftOptionsRestrictionAndLagoonAfterSelection(t *testing.T) {
	for _, o := range []GameOptions{{Ruleset: "base", ActionCards: "draft"}, {Ruleset: "marine", ActionCards: "unknown"}} {
		if _, err := NormalizeOptions(o, 2); err == nil {
			t.Fatal("invalid action mode accepted")
		}
	}
	if _, err := NormalizeOptions(GameOptions{Ruleset: "marine", ActionCards: "draft"}, 1); err == nil {
		t.Fatal("solo draft inadvertently opened")
	}
	o := matchOptions()
	o.Ruleset = "marine"
	o.ActionCards = "draft"
	o.Maps = []string{"14", "0"}
	s, err := NewConfigured([]string{"甲", "乙"}, 719, o)
	if err != nil {
		t.Fatal(err)
	}
	if len(s.Players[0].Hand) != 0 || len(s.Players[0].Objectives) != 0 {
		t.Fatal("lagoon searched before draft")
	}
	for s.ActionDraft != nil {
		who := s.Pending[0].Player
		var cards []string
		if s.ActionDraft.Round == 3 {
			cards = draftFinalSelection(t, s.ActionDraft, who)
		} else {
			cards = s.ActionDraft.Packets[who][:1]
		}
		s = applyOK(t, s, Command{Kind: "actionDraft", Player: who, Cards: cards})
	}
	if len(s.Players[0].Hand) != 9 || s.Pending[0].Count != 5 || len(s.Players[1].Hand) != 8 {
		t.Fatal("lagoon personal setup was not deferred correctly")
	}
}
