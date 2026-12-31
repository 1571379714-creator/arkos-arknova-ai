package heuristicv2

import (
	"sort"
	"strconv"
	"strings"
	"sync"

	"arknova.training/internal/game"
)

// Exact 18 Base->Marine reprinted card IDs with distinct Base-game rules/stats.
var baseReprintIDs = [NumBaseReprints]string{
	"001", "003", "005", "008", "009", "010",
	"011", "101", "102", "131", "207", "208",
	"225", "226", "227", "250", "261", "262",
}

// Exact Rust MapId::ALL_25 canonical order (arknova-core/src/ids.rs:MapId).
var (
	mapGoIDs = [NumMaps]string{
		"0", "A",
		"1a", "2a", "3a", "4a", "5a", "6a", "7a", "8a",
		"1", "2", "3", "4", "5", "6", "7", "8",
		"T1", "9", "10", "11", "12", "13", "14",
	}
	mapRustIDs = [NumMaps]string{
		"map0", "plana",
		"plan1a", "plan2a", "plan3a", "plan4a", "plan5a", "plan6a", "plan7a", "plan8a",
		"plan1", "plan2", "plan3", "plan4", "plan5", "plan6", "plan7", "plan8",
		"plant1", "plan9", "plan10", "plan11", "plan12", "plan13", "plan14",
	}
	mapFamilyIDs = [NumMaps]uint8{
		0, 9,
		1, 2, 3, 4, 5, 6, 7, 8,
		1, 2, 3, 4, 5, 6, 7, 8,
		10, 11, 12, 13, 14, 15, 16,
	}
	actionKindNames = [NumActions]string{
		"animals", "build", "cards", "association", "sponsors",
	}
)

var (
	canonicalOnce      sync.Once
	cardStrToCID       map[string]uint16
	cidToCardStr       [NumCardSlots]string
	baseReprintToIdx   map[string]int
	mapStrToIdx        map[string]uint8
	baseCardIDSet      map[string]bool
	orderedCardIDsList [NumCards]string
)

func initCanonical() {
	canonicalOnce.Do(func() {
		lib, err := game.OriginalLibraryData()
		if err != nil {
			panic("heuristicv2: load OriginalLibraryData: " + err.Error())
		}

		baseSet := make(map[string]bool, 235)
		baseList := make([]string, 0, 235)
		marineSeen := make(map[string]bool, 80)
		marineExtra := make([]string, 0, 61)

		for _, c := range lib.Cards {
			if c.Set == "base" {
				if !baseSet[c.ID] {
					baseSet[c.ID] = true
					baseList = append(baseList, c.ID)
				}
			}
		}
		sort.Strings(baseList)

		for _, c := range lib.Cards {
			if c.Set == "marine" && !baseSet[c.ID] && !marineSeen[c.ID] {
				marineSeen[c.ID] = true
				marineExtra = append(marineExtra, c.ID)
			}
		}
		sort.Strings(marineExtra)

		// Exact Rust Arkos 2.2 CardId(1..=299) ordering:
		// sorted(base 235) + sorted(marine \ base 61) + ["281", "282", "561"].
		// Deprecated Oracle #341 is excluded; #561 (Capybara) is slot 299.
		ordered := make([]string, 0, NumCards)
		ordered = append(ordered, baseList...)
		ordered = append(ordered, marineExtra...)
		ordered = append(ordered, "281", "282", "561")
		if len(ordered) != NumCards {
			panic("heuristicv2: expected 299 canonical cards, got " + strconv.Itoa(len(ordered)))
		}

		cardStrToCID = make(map[string]uint16, NumCards)
		for i, id := range ordered {
			cid := uint16(i + 1)
			cardStrToCID[id] = cid
			cidToCardStr[cid] = id
			orderedCardIDsList[i] = id
		}
		baseCardIDSet = baseSet

		baseReprintToIdx = make(map[string]int, NumBaseReprints)
		for i, id := range baseReprintIDs {
			baseReprintToIdx[id] = i
		}

		mapStrToIdx = make(map[string]uint8, NumMaps*2)
		for i := 0; i < NumMaps; i++ {
			mapStrToIdx[strings.ToLower(mapGoIDs[i])] = uint8(i)
			mapStrToIdx[strings.ToLower(mapRustIDs[i])] = uint8(i)
		}
	})
}

// CanonicalCardID maps a printed card ID ("001".."561") to its canonical 1..299 index.
// Returns CardIDUnknown (0) for empty, unknown, or dummy IDs.
func CanonicalCardID(id string) uint16 {
	initCanonical()
	if id == "" {
		return CardIDUnknown
	}
	return cardStrToCID[id]
}

// CardIDString maps a canonical 1..299 card index back to its printed string ID.
// Returns "" for 0 or out-of-range indices.
func CardIDString(cid uint16) string {
	initCanonical()
	if cid == 0 || int(cid) >= len(cidToCardStr) {
		return ""
	}
	return cidToCardStr[cid]
}

// AllCanonicalCardIDs returns the 299 canonical card IDs in exact 1..299 index order.
func AllCanonicalCardIDs() [NumCards]string {
	initCanonical()
	return orderedCardIDsList
}

// IsBaseGameCard reports whether id belongs to the 235-card Base game catalog.
func IsBaseGameCard(id string) bool {
	initCanonical()
	return baseCardIDSet[id]
}

// IsBaseReprint reports whether id is one of the 18 Base->Marine reprinted cards.
func IsBaseReprint(id string) bool {
	initCanonical()
	_, ok := baseReprintToIdx[id]
	return ok
}

// BaseReprintIndex returns 0..17 for the 18 Base->Marine reprints, or -1 otherwise.
func BaseReprintIndex(id string) int {
	initCanonical()
	if idx, ok := baseReprintToIdx[id]; ok {
		return idx
	}
	return -1
}

// BaseReprintIDs returns the 18 reprinted Base card IDs in sorted order.
func BaseReprintIDs() [NumBaseReprints]string {
	return baseReprintIDs
}

// CanonicalMapID maps Go ("0","A","1".."8","1a".."8a","9".."14","T1") or Rust
// ("map0","plana","plan1".."plan14","plant1") map IDs to Rust MapId::ALL_25 index 0..24.
func CanonicalMapID(id string) (uint8, bool) {
	initCanonical()
	key := strings.ToLower(strings.TrimSpace(id))
	if key == "" {
		return 0, false
	}
	idx, ok := mapStrToIdx[key]
	return idx, ok
}

// MapIDGoString returns Go's canonical map ID string for index 0..24 (default "0").
func MapIDGoString(idx uint8) string {
	if int(idx) >= NumMaps {
		return "0"
	}
	return mapGoIDs[idx]
}

// MapIDRustString returns Rust's canonical MapId string for index 0..24 (default "map0").
func MapIDRustString(idx uint8) string {
	if int(idx) >= NumMaps {
		return "map0"
	}
	return mapRustIDs[idx]
}

// MapFamilyID returns the 17-family mechanic group index (0..16) for map index 0..24.
func MapFamilyID(idx uint8) uint8 {
	if int(idx) >= NumMaps {
		return 0
	}
	return mapFamilyIDs[idx]
}

// CanonicalActionKind maps an action kind string to Rust ActionKind order:
// 0=animals, 1=build, 2=cards, 3=association, 4=sponsors.
func CanonicalActionKind(kind string) (uint8, bool) {
	switch strings.ToLower(strings.TrimSpace(kind)) {
	case "animals":
		return ActionAnimals, true
	case "build":
		return ActionBuild, true
	case "cards":
		return ActionCards, true
	case "association":
		return ActionAssociation, true
	case "sponsors":
		return ActionSponsors, true
	default:
		return 0, false
	}
}

// ActionKindString returns the canonical action name for index 0..4.
func ActionKindString(idx uint8) string {
	if int(idx) >= NumActions {
		return ""
	}
	return actionKindNames[idx]
}

// CanonicalActionVariant maps (kind, variant 1..4) to the 0..19 Marine action variant index.
func CanonicalActionVariant(kind string, variant int) (uint8, bool) {
	a, ok := CanonicalActionKind(kind)
	if !ok || variant < 1 || variant > 4 {
		return 0, false
	}
	return a*4 + uint8(variant-1), true
}

// ParseActionVariantID parses strings like "animals_1".."sponsors_4".
func ParseActionVariantID(s string) (actionIdx uint8, variant uint8, variantIdx20 uint8, ok bool) {
	parts := strings.SplitN(strings.TrimSpace(strings.ToLower(s)), "_", 2)
	if len(parts) != 2 {
		return 0, 0, 0, false
	}
	a, okA := CanonicalActionKind(parts[0])
	v, err := strconv.Atoi(parts[1])
	if !okA || err != nil || v < 1 || v > 4 {
		return 0, 0, 0, false
	}
	return a, uint8(v), a*4 + uint8(v-1), true
}

// ActionVariantSlot25 maps (actionIdx 0..4, variant 0..4) into E_variant[25][2].
// variant=0 is the base face; variant=1..4 are the four Marine Worlds variants.
func ActionVariantSlot25(actionIdx uint8, variant uint8) uint8 {
	if actionIdx >= NumActions {
		actionIdx = 0
	}
	if variant > 4 {
		variant = 0
	}
	return actionIdx*5 + variant
}

// CanonicalTag normalizes Go/Rust icon & tag aliases into Rust 2.2 canonical names.
func CanonicalTag(tag string) string {
	switch strings.ToLower(strings.TrimSpace(tag)) {
	case "petting", "pet":
		return "pet"
	case "research", "science":
		return "science"
	case "large_bird_aviary", "aviary":
		return "aviary"
	case "sea", "sea_animal":
		return "sea_animal"
	default:
		return strings.ToLower(strings.TrimSpace(tag))
	}
}

// CanonicalBuildingKind normalizes Go/Rust building kind strings.
func CanonicalBuildingKind(kind string) string {
	k := strings.ToLower(strings.TrimSpace(kind))
	if strings.HasPrefix(k, "standard_") {
		return "enclosure"
	}
	switch k {
	case "large_bird_aviary", "aviary":
		return "aviary"
	default:
		return k
	}
}

// CanonicalUniversity normalizes Go university IDs to Rust University enum strings.
func CanonicalUniversity(u string) string {
	switch strings.ToLower(strings.TrimSpace(u)) {
	case "science", "science2":
		return "science2"
	case "reputation", "science_rep":
		return "science_rep"
	case "hand":
		return "hand"
	default:
		return strings.ToLower(strings.TrimSpace(u))
	}
}

// IsActionDraftEnabled reports whether s uses Marine Worlds Action Draft.
func IsActionDraftEnabled(s *game.State) bool {
	if s == nil {
		return false
	}
	if strings.EqualFold(s.Options.ActionCards, "draft") || s.ActionDraft != nil {
		return true
	}
	for i := range s.Players {
		for _, ac := range s.Players[i].Actions {
			if ac.Variant >= 1 && ac.Variant <= 4 {
				return true
			}
		}
	}
	return false
}

// ModeBitForState returns the required ModeMask bit(s) for s aligned with A22_EXPORT_SPEC Appendix A.1.
// Peaceful games return (baseModeBit | ModeBitPeaceful) so ModeMask checks enforce BOTH bits
// via `(mask & req) == req` — guaranteeing Phase A (0x001) cleanly gates out Peaceful games!
// Returns 0 for 1P solo or invalid states (never matches any ModeMask).
func ModeBitForState(s *game.State) uint32 {
	if s == nil {
		return 0
	}
	n := len(s.Players)
	if n < 2 || n > 4 {
		return 0
	}
	isMarine := strings.EqualFold(s.Ruleset, "marine")
	isDraft := isMarine && IsActionDraftEnabled(s)

	var base uint32
	switch n {
	case 2:
		if !isMarine {
			base = Mode2PBase
		} else if isDraft {
			base = Mode2PMarineDraft
		} else {
			base = Mode2PMarineNoDraft
		}
	case 3:
		if !isMarine {
			base = Mode3PBase
		} else if isDraft {
			base = Mode3PMarineDraft
		} else {
			base = Mode3PMarineNoDraft
		}
	case 4:
		if isMarine && isDraft {
			base = Mode4PMarineDraft
		} else {
			base = Mode4PBaseOrNoDraft
		}
	}
	if s.Options.Peaceful {
		return base | ModeBitPeaceful
	}
	return base
}

// ModeMaskMatches checks whether modeMask authorizes requiredBits (handling compound Peaceful bits).
func ModeMaskMatches(modeMask, requiredBits uint32) bool {
	return requiredBits != 0 && (modeMask&requiredBits) == requiredBits
}
