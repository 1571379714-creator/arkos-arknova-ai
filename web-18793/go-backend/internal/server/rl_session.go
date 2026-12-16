//go:build rlbridge

package server

import (
	"arknova.training/internal/game"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"sort"
	"time"
)

// RLSession executes training actions without opening a server or room.
// Training forbids voluntary undo, with an authorized mandatory venom revision.
// Only the current actor's projected decision is sent.
type RLSession struct {
	room       Room
	draft      *game.RLRelocationDraft
	remembered map[int]map[string]bool
	seenEvents map[int][]game.View
}

func NewRLSession(s *game.State) *RLSession {
	return &RLSession{room: Room{State: s, History: []*game.State{game.Clone(s)}}}
}

func (s *RLSession) Decision() (game.RLDecision, error) {
	state := s.room.State
	if state.Resolution != nil && state.Resolution.Action == "venom_repair" {
		c := game.Command{Kind: "undo", Player: state.Active, Mode: "venom-restart"}
		if _, _, err := s.room.undo(c); err != nil {
			return game.RLDecision{}, err
		}
		raw, _ := json.Marshal(c)
		d := game.RLDecision{Player: state.Active, Observation: state.Project(state.Active), Candidates: []game.Command{c},
			IDs: []string{fmt.Sprintf("%x", sha256.Sum256(append(raw, []byte(fmt.Sprint(len(s.room.Events)))...)))}, Mandatory: true,
			EventID: fmt.Sprintf("venom-revision-%d", len(s.room.Events)), Coverage: "experimental-command-grammar-not-certified"}
		return s.decorate(d), nil
	}
	if s.reconstructing() {
		d, err := game.RLReconstructionParameters(s.room.State, s.draft)
		return s.decorate(d), err
	}
	d, err := game.RLObserve(s.room.State)
	return s.decorate(d), err
}

func (s *RLSession) decorate(d game.RLDecision) game.RLDecision {
	d.Sequence = len(s.room.Events)
	d.RevisionEvents = s.seenEvents[d.Player]
	for id := range s.remembered[d.Player] {
		d.RevisionMemory = append(d.RevisionMemory, id)
	}
	sort.Strings(d.RevisionMemory)
	return d
}
func (s *RLSession) LastUndoTarget() *int {
	if len(s.room.Events) == 0 {
		return nil
	}
	return s.room.Events[len(s.room.Events)-1].UndoTo
}

func (s *RLSession) DecisionProfiled() (game.RLDecision, game.RLTiming, error) {
	if s.reconstructing() || s.room.State.Resolution != nil && s.room.State.Resolution.Action == "venom_repair" {
		started := time.Now()
		d, e := s.Decision()
		return d, game.RLTiming{GenerationSeconds: time.Since(started).Seconds()}, e
	}
	d, timing, err := game.RLObserveProfiled(s.room.State)
	return s.decorate(d), timing, err
}

func (s *RLSession) Step(c game.Command) (*game.State, error) {
	if c.Kind == "undo" {
		if c.Mode != "venom-restart" {
			return nil, fmt.Errorf("ordinary undo is disabled for AI training")
		}
		next, event, err := s.room.undo(c)
		if err != nil {
			return nil, err
		}
		// Preserve only card identities that each viewer actually saw. Never
		// copy the full deck or another player's hidden hand into memory.
		if s.remembered == nil {
			s.remembered = map[int]map[string]bool{}
		}
		if s.seenEvents == nil {
			s.seenEvents = map[int][]game.View{}
		}
		for viewer := range s.room.State.Players {
			if s.remembered[viewer] == nil {
				s.remembered[viewer] = map[string]bool{}
			}
			for _, old := range s.room.History[*event.UndoTo:] {
				view := old.Project(viewer)
				s.seenEvents[viewer] = append(s.seenEvents[viewer], view)
				ids := append(append([]string{}, view.Players[viewer].Hand...), view.Revealed...)
				if view.Resolution != nil && view.Resolution.Input != nil {
					ids = append(ids, view.Resolution.Input.Cards...)
				}
				for _, id := range ids {
					if id != "" {
						s.remembered[viewer][id] = true
					}
				}
			}
		}
		s.room.State = next
		s.room.Events = append(s.room.Events, event)
		s.room.History = append(s.room.History, game.Clone(next))
		s.draft = nil
		return next, nil
	}
	if c.Kind == "rlParameter" {
		return s.parameter(c)
	}
	if s.draft != nil {
		return nil, fmt.Errorf("finish the current parameter draft first")
	}
	return s.ReplayStep(c)
}

// ReplayStep preserves historical evidence, including old undo commands. It
// is deliberately not exposed by the training protocol and makes no samples.
func (s *RLSession) ReplayStep(c game.Command) (*game.State, error) {
	var next *game.State
	var err error
	event := game.Event{Seq: len(s.room.Events) + 1, Command: c}
	if c.Kind == "undo" {
		// Mandatory poisoned-turn repair remains prohibited for training.
		if c.Mode != "step" && c.Mode != "turn" {
			return nil, fmt.Errorf("only ordinary public-boundary undo allowed")
		}
		next, event, err = s.room.undo(c)
	} else {
		next, err = game.Apply(s.room.State, c)
	}
	if err != nil {
		return nil, err
	}
	s.room.State = next
	s.room.Events = append(s.room.Events, event)
	s.room.History = append(s.room.History, game.Clone(next))
	return next, nil
}

func (s *RLSession) reconstructing() bool {
	r := s.room.State.Resolution
	return r != nil && r.Input != nil && r.Input.Kind == "reconstruction"
}
func (s *RLSession) parameter(c game.Command) (*game.State, error) {
	if !s.reconstructing() {
		return nil, fmt.Errorf("parameter outside reconstruction")
	}
	d, e := s.Decision()
	if e != nil {
		return nil, e
	}
	raw, _ := json.Marshal(c)
	valid := false
	for _, option := range d.Candidates {
		b, _ := json.Marshal(option)
		if string(raw) == string(b) {
			valid = true
			break
		}
	}
	if !valid {
		return nil, fmt.Errorf("invalid or stale reconstruction parameter")
	}
	if s.draft == nil {
		s.draft = &game.RLRelocationDraft{Stage: "buildings"}
	}
	switch c.Choice {
	case "building":
		s.draft.Buildings = append(s.draft.Buildings, c.Enclosures[0])
	case "positions":
		s.draft.Stage = "placements"
	case "place":
		moves := append(append([]game.Relocation{}, s.draft.Relocations...), c.Relocations[0])
		if len(moves) == len(s.draft.Buildings) {
			next, e := s.ReplayStep(game.Command{Kind: "choice", Player: c.Player, Choice: "relocate", Relocations: moves, ConfirmTurn: true})
			if e != nil {
				return nil, e
			}
			s.draft = nil
			return next, nil
		}
		s.draft.Relocations = moves
	default:
		return nil, fmt.Errorf("unknown parameter")
	}
	return s.room.State, nil
}
