//go:build rlbridge

package game

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"sort"
	"time"
)

// RLDecision is deliberately separate from Advice: no heuristic scores enter
// the learner. Coverage is a release gate, not an assertion of completeness.
type RLDecision struct {
	Player         int                `json:"player"`
	Observation    View               `json:"observation"`
	Candidates     []Command          `json:"candidates"`
	IDs            []string           `json:"ids"`
	Coverage       string             `json:"coverage"`
	Draft          *RLRelocationDraft `json:"draft,omitempty"`
	Continuations  []*Resolution      `json:"continuations,omitempty"`
	Sequence       int                `json:"sequence"`
	Mandatory      bool               `json:"mandatory,omitempty"`
	RevisionMemory []string           `json:"revisionMemory,omitempty"`
	RevisionEvents []View             `json:"revisionEvents,omitempty"`
	EventID        string             `json:"eventID,omitempty"`
}

type RLContractError struct {
	Code    string
	Message string
}

func (e *RLContractError) Error() string { return e.Code + ": " + e.Message }

func rlCommandID(raw []byte) string { return fmt.Sprintf("%x", sha256.Sum256(raw)) }

// Pending public control flow is necessary to validate nested effects. The
// bot's older View-only model omitted this stack and could falsely finish a
// nested reward as though it were the whole turn. Reuse Project's visibility
// rules for each frame; never copy private state or deck into this model.
func rlProjectedModel(s *State, who int) (*State, View, []*Resolution, error) {
	m, v, e := strategyModel(s, who)
	if e != nil {
		return m, v, nil, e
	}
	frames := []*Resolution{}
	for _, r := range s.ResolutionStack {
		copyState := *s
		copyState.Resolution = r
		projected := copyState.Project(who).Resolution
		b, _ := json.Marshal(projected)
		frame := &Resolution{}
		if e = json.Unmarshal(b, frame); e != nil {
			return nil, v, nil, e
		}
		frames = append(frames, frame)
	}
	m.ResolutionStack = frames
	return m, v, frames, nil
}

func RLObserve(s *State) (RLDecision, error) {
	return rlObserve(s, nil)
}

// Timing is opt-in protocol diagnostics and never a policy input. Times are
// disjoint within one call; sums across concurrent processes are CPU/service
// work, not additive wall-clock throughput.
type RLTiming struct {
	ProjectionSeconds float64 `json:"projectionSeconds"`
	GenerationSeconds float64 `json:"candidateGenerationSeconds"`
	ValidationSeconds float64 `json:"candidateValidationSeconds"`
	OrderingSeconds   float64 `json:"candidateOrderingSeconds"`
	RawCandidates     int     `json:"rawCandidates"`
}

func RLObserveProfiled(s *State) (RLDecision, RLTiming, error) {
	timing := RLTiming{}
	d, e := rlObserve(s, &timing)
	return d, timing, e
}

func rlObserve(s *State, timing *RLTiming) (RLDecision, error) {
	started := time.Now()
	who := DecisionPlayer(s)
	if s != nil && s.Resolution != nil && s.Resolution.Action == "venom_repair" {
		return RLDecision{Player: who, Coverage: "experimental-command-grammar-not-certified"},
			&RLContractError{Code: "MANDATORY_REVISION_CONFLICTS_WITH_NO_UNDO", Message: "shared rule engine requires whole-turn revision; AI training forbids revision; no terminal reward"}
	}
	if who >= 0 && s.Resolution != nil && s.Resolution.Input != nil && s.Resolution.Input.Kind == "reconstruction" {
		return RLReconstructionParameters(s, nil)
	}
	d := RLDecision{Player: who, Coverage: "experimental-command-grammar-not-certified"}
	if who < 0 {
		return d, fmt.Errorf("no decision")
	}
	m, v, frames, err := rlProjectedModel(s, who)
	if err != nil {
		return d, err
	}
	d.Observation = v
	d.Continuations = frames
	m.VenomRemovedOwn = s.VenomRemovedOwn
	m.VenomSettled = s.VenomSettled
	if s.Ruleset != "base" || s.Options.ActionCards != "base" {
		return d, fmt.Errorf("PPO adapter currently audits base action cards/base rules only")
	}
	if timing != nil {
		timing.ProjectionSeconds = time.Since(started).Seconds()
	}
	started = time.Now()
	raw := rlCandidates(m, who)
	// Optional operations must not disappear merely because they are not in
	// the previous bot's preferred action set.
	p := &m.Players[who]
	for _, id := range p.BonusTiles {
		raw = append(raw, Command{Kind: "useBonus", Player: who, Choice: id, UseBonus: id, ConfirmTurn: true})
	}
	for _, id := range p.Stored {
		raw = append(raw, Command{Kind: "returnStored", Player: who, Cards: []string{id}, ConfirmTurn: true})
	}
	if timing != nil {
		timing.GenerationSeconds = time.Since(started).Seconds()
		timing.RawCandidates = len(raw)
	}
	started = time.Now()
	seen := map[string]Command{}
	for _, c := range raw {
		// Only a projected model decides admission. Never probe unknown real
		// opponent cards/deck to decide what the actor is allowed to see.
		next, e := Apply(m, c)
		if e != nil {
			continue
		}
		if !rlCheckAnimalPrefix(m, next, c, who) {
			continue
		}
		b, _ := json.Marshal(c)
		seen[string(b)] = c
	}
	if timing != nil {
		timing.ValidationSeconds = time.Since(started).Seconds()
	}
	started = time.Now()
	keys := []string{}
	for k := range seen {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		d.Candidates = append(d.Candidates, seen[k])
		d.IDs = append(d.IDs, fmt.Sprintf("%x", sha256.Sum256([]byte(k))))
	}
	if timing != nil {
		timing.OrderingSeconds = time.Since(started).Seconds()
	}
	if len(d.Candidates) == 0 {
		return d, fmt.Errorf("no generated legal command: phase=%s pending=%v resolution=%v", m.Phase, m.Pending, m.Resolution)
	}
	return d, nil
}
