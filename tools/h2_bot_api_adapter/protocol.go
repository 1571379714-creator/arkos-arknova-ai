package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
)

// ChooseActionRequest matches arkos_bot_api/match_runner.py HttpExternalBot.select_action.
type ChooseActionRequest struct {
	GameID       string         `json:"game_id"`
	Seat         int            `json:"seat"`
	Config       MatchConfig    `json:"config"`
	Observation  RawObservation `json:"observation"`
	LegalActions []string       `json:"legal_actions"`
	HistoryKeys  []string       `json:"history_keys"`
	Preset       string         `json:"preset,omitempty"`
}

// MatchConfig mirrors the public game configuration in arkos_bot_api.
// Note: Seed is accepted for protocol compatibility but NEVER passed into Go search
// state to guarantee strict zero-leakage (Go search always receives Seed=1).
type MatchConfig struct {
	Seed        int64    `json:"seed"`
	NPlayers    int      `json:"n_players"`
	Ruleset     string   `json:"ruleset"`
	MarineDraft bool     `json:"marine_draft"`
	Peaceful    bool     `json:"peaceful"`
	SeatMaps    []string `json:"seat_maps"`
	PromoPacks  []string `json:"promo_packs,omitempty"`
}

// ChooseActionResponse matches arkos_bot_api/PROTOCOL.md (Path A).
type ChooseActionResponse struct {
	ActionKey string  `json:"action_key"`
	ActionIdx int     `json:"action_idx"`
	MatchKind string  `json:"match_kind,omitempty"`
	Preset    string  `json:"preset,omitempty"`
	Method    string  `json:"method,omitempty"`
	Frame     string  `json:"frame,omitempty"`
	LatencyMs float64 `json:"latency_ms,omitempty"`
}

// RawObservation parses the sanitized Rust GameState::to_snapshot_json output.
// Hidden fields (deck, final_deck, base_project_deck, final_discard) are intentionally
// omitted from this struct so they can NEVER be read even if a non-sanitized payload arrives.
type RawObservation struct {
	ViewerSeat            *int                         `json:"viewer_seat,omitempty"`
	Over                  bool                         `json:"over"`
	Scores                []int                        `json:"scores,omitempty"`
	Current               int                          `json:"current"`
	BreakPos              int                          `json:"break_pos"`
	BreakBy               *int                         `json:"break_by,omitempty"`
	EndBy                 *int                         `json:"end_by,omitempty"`
	FinalTurns            *int                         `json:"final_turns,omitempty"`
	FinalCardDiscarded    bool                         `json:"final_card_discarded"`
	Donations             int                          `json:"donations"`
	DeckSize              int                          `json:"deck_size"`
	Discard               []string                     `json:"discard"`
	Display               []*string                    `json:"display"`
	DisplayMarks          map[string]int               `json:"display_marks,omitempty"`
	FinalDeckSize         int                          `json:"final_deck_size"`
	FinalDiscardSize      int                          `json:"final_discard_size"`
	BaseProjects          []string                     `json:"base_projects"`
	BaseProjectDeckSize   int                          `json:"base_project_deck_size"`
	Projects              []string                     `json:"projects"`
	ProjectTokens         map[string]map[string]any    `json:"project_tokens,omitempty"`
	PartnerZoosAvailable  []string                     `json:"partner_zoos_available"`
	UniversitiesAvailable []string                     `json:"universities_available"`
	AnimalUniversityTaken bool                         `json:"animal_university_taken"`
	BonusTiles            map[string][]string          `json:"bonus_tiles,omitempty"`
	Borrowed              []any                        `json:"borrowed,omitempty"`
	ActionDraft           *RawActionDraft              `json:"action_draft,omitempty"`
	StackDepth            int                          `json:"stack_depth"`
	StackTop              *RawStackTop                 `json:"stack_top,omitempty"`
	Players               []RawPlayer                  `json:"players"`
}

type RawStackTop struct {
	Kind   string `json:"kind"`
	Player int    `json:"player"`
}

type RawActionDraft struct {
	Round     int           `json:"round"`
	Packets   []DraftPacket `json:"packets"`
	Kept      [][]string    `json:"kept"`
	Required  []*string     `json:"required"`
	Final     [][]string    `json:"final"`
	Submitted []bool        `json:"submitted"`
}

// DraftPacket handles both viewer's visible []string packet and opponents' {"hidden_count": N}.
type DraftPacket struct {
	Cards       []string
	HiddenCount int
	Hidden      bool
}

func (p *DraftPacket) UnmarshalJSON(data []byte) error {
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		*p = DraftPacket{}
		return nil
	}
	if trimmed[0] == '[' {
		var cards []string
		if err := json.Unmarshal(trimmed, &cards); err != nil {
			return err
		}
		*p = DraftPacket{Cards: cards, HiddenCount: len(cards), Hidden: false}
		return nil
	}
	var hidden struct {
		HiddenCount int `json:"hidden_count"`
	}
	if err := json.Unmarshal(trimmed, &hidden); err != nil {
		return err
	}
	*p = DraftPacket{HiddenCount: hidden.HiddenCount, Hidden: true}
	return nil
}

// RawPlayer mirrors Player::to_snapshot_json + sanitize_observation.
// Private fields (Hand, FinalCards, StoredCards, Tucked, MarinePouches) are ONLY consumed
// when pl.Idx == viewerSeat; for all other seats they are unconditionally ignored.
type RawPlayer struct {
	Idx                  int                   `json:"idx"`
	Appeal               int                   `json:"appeal"`
	Conservation         int                   `json:"conservation"`
	VictoryPoints        int                   `json:"victory_points"`
	Money                int                   `json:"money"`
	Reputation           int                   `json:"reputation"`
	XTokens              int                   `json:"xtokens"`
	Workers              int                   `json:"workers"`
	WorkersOut           map[string]int        `json:"workers_out,omitempty"`
	Slots                []string              `json:"slots"`
	Upgraded             []string              `json:"upgraded"`
	ActionVariants       map[string]int        `json:"action_variants,omitempty"`
	ActionTokens         map[string][]string   `json:"action_tokens,omitempty"`
	Hand                 []string              `json:"hand,omitempty"`
	HandSize             *int                  `json:"hand_size,omitempty"`
	PublicHand           []string              `json:"public_hand,omitempty"`
	ZooCards             []string              `json:"zoo_cards,omitempty"`
	FinalCards           []string              `json:"final_cards,omitempty"`
	FinalCardsCount      *int                  `json:"final_cards_count,omitempty"`
	Housing              map[string][2]int     `json:"housing,omitempty"`
	AquariumAnimals      []string              `json:"aquarium_animals,omitempty"`
	AquariumBuilt        bool                  `json:"aquarium_built"`
	CardTokens           map[string]any        `json:"card_tokens,omitempty"`
	Tucked               []string              `json:"tucked,omitempty"`
	MarinePouches        map[string][]string   `json:"marine_pouches,omitempty"`
	Tokens               []bool                `json:"tokens,omitempty"`
	PartnerZoos          []string              `json:"partner_zoos,omitempty"`
	Universities         []string              `json:"universities,omitempty"`
	SupportHistory       [][]any               `json:"support_history,omitempty"`
	Donations            int                   `json:"donations"`
	ClaimedTrackTiles    []string              `json:"claimed_track_tiles,omitempty"`
	UsedTrackTiles       []string              `json:"used_track_tiles,omitempty"`
	DevelopmentClaims    []string              `json:"development_claims,omitempty"`
	DiscardBoostUnlocked bool                  `json:"discard_boost_unlocked"`
	StoredCards          []string              `json:"stored_cards,omitempty"`
	StoredCardsCount     *int                  `json:"stored_cards_count,omitempty"`
	RescuedAnimals       []string              `json:"rescued_animals,omitempty"`
	ClaimedContinents    []string              `json:"claimed_continents,omitempty"`
	Camouflages          []string              `json:"camouflages,omitempty"`
	FullCoverScored      bool                  `json:"full_cover_scored"`
	LastAction           *string               `json:"last_action,omitempty"`
	TurnsTaken           int                   `json:"turns_taken"`
	Buildings            []RawBuilding         `json:"buildings,omitempty"`
}

type RawBuilding struct {
	ID        int      `json:"id"`
	Kind      string   `json:"kind"`
	Size      int      `json:"size"`
	Cells     [][2]int `json:"cells"`
	Occupied  bool     `json:"occupied"`
	Used      int      `json:"used"`
	Name      *string  `json:"name,omitempty"`
	ExtraSize int      `json:"extra_size,omitempty"`
}

// ParsedActionKey represents a single canonical JSON action key from arkos_bot_api.
type ParsedActionKey struct {
	Index     int
	Raw       string // exact original string from legal_actions
	Canonical string // compact canonical JSON string
	Verb      string
	Args      []any
}

// CanonicalizeActionKey parses a JSON array action key and returns its compact JSON representation
// along with its decoded elements.
func CanonicalizeActionKey(raw string) (string, []any, error) {
	dec := json.NewDecoder(strings.NewReader(raw))
	dec.UseNumber()
	var arr []any
	if err := dec.Decode(&arr); err != nil {
		return "", nil, fmt.Errorf("invalid action key JSON %q: %w", raw, err)
	}
	b, err := json.Marshal(arr)
	if err != nil {
		return "", nil, err
	}
	return string(b), arr, nil
}

// ParseLegalActions decodes all legal action keys in order.
func ParseLegalActions(legal []string) []ParsedActionKey {
	out := make([]ParsedActionKey, len(legal))
	for i, raw := range legal {
		canon, arr, err := CanonicalizeActionKey(raw)
		if err != nil {
			out[i] = ParsedActionKey{Index: i, Raw: raw, Canonical: strings.TrimSpace(raw)}
			continue
		}
		verb := ""
		if len(arr) > 0 {
			verb = asString(arr[0])
		}
		out[i] = ParsedActionKey{
			Index:     i,
			Raw:       raw,
			Canonical: canon,
			Verb:      verb,
			Args:      arr,
		}
	}
	return out
}

func asString(v any) string {
	switch x := v.(type) {
	case string:
		return x
	case json.Number:
		return x.String()
	case float64:
		return strconv.FormatInt(int64(x), 10)
	case int:
		return strconv.Itoa(x)
	default:
		return ""
	}
}

func asInt(v any) (int, bool) {
	switch x := v.(type) {
	case json.Number:
		if n, err := x.Int64(); err == nil {
			return int(n), true
		}
		if f, err := x.Float64(); err == nil {
			return int(f), true
		}
		return 0, false
	case float64:
		return int(x), true
	case int:
		return x, true
	case int64:
		return int(x), true
	case string:
		if n, err := strconv.Atoi(x); err == nil {
			return n, true
		}
		return 0, false
	default:
		return 0, false
	}
}
