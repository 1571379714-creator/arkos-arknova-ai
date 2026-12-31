package game

import (
	"fmt"
	"slices"
	"sort"
	"sync"
)

// fastCloneEnabled is set to true in state_clone_fast.go init() when built with -tags fastclone.
var fastCloneEnabled = false

// FastCloneEnabled reports whether the binary was compiled with -tags fastclone.
func FastCloneEnabled() bool { return fastCloneEnabled }

// BuildTags returns compile-time performance tags active in this build (exposed via /api/health).
func BuildTags() []string {
	if fastCloneEnabled {
		return []string{"fastclone"}
	}
	return []string{}
}

// StableObservationModelFast constructs a zero-JSON, zero-leakage sandbox copy of s
// from viewer's public+own perspective, preserving ResolutionStack and venom control flags.
//
// Key invariants (Arkos-H2 §3.2 & A-P0-2):
//   - Never copies RNG Seed, Deck/Discard/ObjectiveDeck order, or opponent private hands/objectives/pouch/tucked.
//   - Populates opponent hands, opponent stored slots (preserving StoredCount for Caves map income),
//     Deck, Discard, ObjectiveDeck, and ObjectiveDiscard with deterministic DISTINCT !visible neutral
//     dummy card IDs so multi-card discards (e.g. 2-4P Break handLimit+3 or multi-card blind draws)
//     pass actions.go duplicate checks cleanly without ever leaking hidden cards.
//   - Returns knownCards containing ONLY truly observed card IDs (viewer hand, viewer objectives,
//     public display when not setup/actionDraft, public revealed, viewer Resolution/Stack Input.Cards),
//     strictly excluding every assigned dummy ID.
func StableObservationModelFast(s *State, viewer int) (*State, map[string]bool, error) {
	if s == nil || viewer < 0 || viewer >= len(s.Players) {
		return nil, nil, fmt.Errorf("玩家身份无效")
	}

	m := Clone(s)
	m.Seed = 1
	m.ConfirmationEnabled = true
	m.Messages = nil
	if m.Phase != "ended" {
		m.ScoreDetails = nil
	}

	// Scrub Display before setup/actionDraft reveal (matches State.Project).
	if m.Phase == "setup" || m.Phase == "actionDraft" {
		m.Display = []string{}
	}

	// Scrub ActionDraft to viewer-only data.
	if m.ActionDraft != nil {
		d := m.ActionDraft
		d.Pool = nil
		for i := range d.Packets {
			if i != viewer {
				d.Packets[i] = nil
			}
		}
		for i := range d.Kept {
			if i != viewer {
				d.Kept[i] = nil
			}
		}
		for i := range d.Required {
			if i != viewer {
				d.Required[i] = nil
			}
		}
		for i := range d.Final {
			if i != viewer {
				d.Final[i] = nil
			}
		}
	}

	// Scrub Resolution and every ResolutionStack frame for non-viewer players.
	if m.Resolution != nil && m.Resolution.Player != viewer {
		m.Resolution.Input = nil
		m.Resolution.ProofHand = nil
	}
	for _, frame := range m.ResolutionStack {
		if frame == nil {
			return nil, nil, fmt.Errorf("nil public continuation frame")
		}
		if frame.Player != viewer {
			frame.Input = nil
			frame.ProofHand = nil
		}
	}

	// Collect strictly observable card IDs BEFORE assigning neutral dummies.
	known := make(map[string]bool, 32)
	visible := make(map[string]bool, 64)
	markKnown := func(id string) {
		if id != "" {
			known[id] = true
			visible[id] = true
		}
	}
	markVisible := func(id string) {
		if id != "" {
			visible[id] = true
		}
	}

	// Viewer's private known cards.
	me := &m.Players[viewer]
	for _, id := range me.Hand {
		markKnown(id)
	}
	for _, id := range me.Objectives {
		markKnown(id)
	}
	for _, id := range me.Stored {
		markVisible(id)
	}
	for _, id := range me.Pouch {
		markVisible(id)
	}
	for _, tucked := range me.Tucked {
		for _, id := range tucked {
			markVisible(id)
		}
	}
	for _, id := range me.Rescued {
		markVisible(id)
	}

	// All players' public played cards (and all hands/objectives once game ended).
	for i := range m.Players {
		p := &m.Players[i]
		for _, id := range p.Played {
			markVisible(id)
		}
		if m.Phase == "ended" && i != viewer {
			for _, id := range p.Hand {
				markVisible(id)
			}
			for _, id := range p.Objectives {
				markVisible(id)
			}
		}
	}

	// Public display, revealed, projects, and viewer's resolution inputs.
	for _, id := range m.Display {
		markKnown(id)
	}
	for _, id := range m.Revealed {
		markKnown(id)
	}
	for _, proj := range m.Projects {
		markVisible(proj.ID)
	}
	if m.Resolution != nil && m.Resolution.Player == viewer && m.Resolution.Input != nil {
		for _, id := range m.Resolution.Input.Cards {
			markKnown(id)
		}
	}
	for _, frame := range m.ResolutionStack {
		if frame.Player == viewer && frame.Input != nil {
			for _, id := range frame.Input.Cards {
				markKnown(id)
			}
		}
	}

	// Build deterministic distinct neutral dummy pools from !visible catalog entries.
	// Pool ordering depends ONLY on static Catalog + public/viewer visible set -> zero leakage.
	zooPool, objPool := buildNeutralDummyPools(m, visible)
	usedDummies := make(map[string]bool, 64)
	zooCursor := 0
	nextZooDummy := func() string {
		id := zooPool[zooCursor%len(zooPool)]
		zooCursor++
		usedDummies[id] = true
		return id
	}
	objCursor := 0
	nextObjDummy := func() string {
		id := objPool[objCursor%len(objPool)]
		objCursor++
		usedDummies[id] = true
		return id
	}

	// Scrub opponent private areas and populate distinct neutral dummies.
	for i := range m.Players {
		if i == viewer || m.Phase == "ended" {
			continue
		}
		p := &m.Players[i]
		handLen := len(p.Hand)
		storedLen := len(p.Stored)
		p.Hand = make([]string, handLen)
		for j := 0; j < handLen; j++ {
			p.Hand[j] = nextZooDummy()
		}
		if storedLen > 0 {
			// Preserve StoredCount for Caves map income without leaking card identities.
			p.Stored = make([]string, storedLen)
			for j := 0; j < storedLen; j++ {
				p.Stored[j] = nextZooDummy()
			}
		} else {
			p.Stored = nil
		}
		p.Pouch = nil
		p.Tucked = nil
		p.Objectives = []string{}
	}

	// Scrub Deck with distinct neutral dummies (top len(zooPool) draws are all mutually distinct).
	deckLen := len(s.Deck)
	m.Deck = make([]string, deckLen)
	for i := 0; i < deckLen; i++ {
		m.Deck[i] = nextZooDummy()
	}

	// Scrub Discard with distinct neutral dummies; restore discardPet visible choices if active.
	discardLen := len(s.Discard)
	m.Discard = make([]string, discardLen)
	for i := 0; i < discardLen; i++ {
		m.Discard[i] = nextZooDummy()
	}

	// Scrub UnusedProjects unless currently exposed to viewer via unusedProject input.
	m.UnusedProjects = nil
	if m.Resolution != nil && m.Resolution.Player == viewer && m.Resolution.Input != nil {
		in := m.Resolution.Input
		if in.Kind == "discardPet" {
			m.Discard = append(m.Discard, in.Cards...)
		}
		if in.Kind == "unusedProject" {
			m.UnusedProjects = slices.Clone(in.Cards)
		}
	}

	// Scrub ObjectiveDeck with distinct neutral endgame dummies; ObjectiveDiscard is private and not in View.
	m.ObjectiveDeck = make([]string, 12)
	for i := 0; i < 12; i++ {
		m.ObjectiveDeck[i] = nextObjDummy()
	}
	m.ObjectiveDiscard = nil

	// Defense-in-depth: guarantee no dummy ID can ever be treated as known.
	for id := range usedDummies {
		delete(known, id)
	}

	return m, known, nil
}

type neutralDummyCatalog struct {
	tier1 []string
	tier2 []string
	tier3 []string
	objs  []string
}

var (
	neutralDummyOnce    sync.Once
	neutralDummyByRules map[string]neutralDummyCatalog
)

func getNeutralDummyCatalog(ruleset string) neutralDummyCatalog {
	neutralDummyOnce.Do(func() {
		neutralDummyByRules = map[string]neutralDummyCatalog{}
		cat := Catalog()
		ids := make([]string, 0, len(cat))
		seen := make(map[string]bool, len(cat))
		for _, c := range cat {
			if !seen[c.ID] {
				seen[c.ID] = true
				ids = append(ids, c.ID)
			}
		}
		sort.Strings(ids)
		for _, rs := range []string{"base", "marine"} {
			var nc neutralDummyCatalog
			for _, id := range ids {
				d, err := RulesDefinition(rs, id)
				if err != nil {
					continue
				}
				switch d.Kind {
				case "endgame":
					nc.objs = append(nc.objs, id)
				case "animal":
					if !d.Animal.Wave && len(d.Animal.Abilities) == 0 {
						nc.tier1 = append(nc.tier1, id)
					} else if !d.Animal.Wave {
						nc.tier2 = append(nc.tier2, id)
					} else {
						nc.tier3 = append(nc.tier3, id)
					}
				case "sponsor":
					if !d.Sponsor.Wave {
						nc.tier2 = append(nc.tier2, id)
					} else {
						nc.tier3 = append(nc.tier3, id)
					}
				case "project":
					nc.tier2 = append(nc.tier2, id)
				}
			}
			neutralDummyByRules[rs] = nc
		}
	})
	if nc, ok := neutralDummyByRules[ruleset]; ok {
		return nc
	}
	return neutralDummyByRules["base"]
}

func buildNeutralDummyPools(m *State, visible map[string]bool) (zooPool []string, objPool []string) {
	nc := getNeutralDummyCatalog(m.Ruleset)
	zooPool = make([]string, 0, len(nc.tier1)+len(nc.tier2))
	for _, id := range nc.tier1 {
		if !visible[id] {
			zooPool = append(zooPool, id)
		}
	}
	for _, id := range nc.tier2 {
		if !visible[id] {
			zooPool = append(zooPool, id)
		}
	}
	if len(zooPool) < 32 {
		for _, id := range nc.tier3 {
			if !visible[id] {
				zooPool = append(zooPool, id)
			}
		}
	}
	objPool = make([]string, 0, len(nc.objs))
	for _, id := range nc.objs {
		if !visible[id] {
			objPool = append(objPool, id)
		}
	}
	if len(zooPool) == 0 {
		zooPool = []string{"401"}
	}
	if len(objPool) == 0 {
		objPool = []string{"001"}
	}
	return zooPool, objPool
}

// --- Read-only rule & geometry accessors exported cleanly for pkg/heuristicv2 ---

// SettleKnownGains settles deterministic mandatory printed gains (appeal/money/x/cp/rep)
// without choosing optional abilities or blind draws.
func SettleKnownGains(s *State, who int) *State { return strategySettleKnownGains(s, who) }

// ProtectSponsorFourBefore demotes unviable sponsor-4 before-window exchange prefixes.
func ProtectSponsorFourBefore(m *State, who int, rows []StrategyRecommendation) {
	strategyProtectSponsorFourBefore(m, who, rows)
}

// AppealIncome returns break money income for the given appeal value.
func AppealIncome(appeal int) int { return appealIncome(appeal) }

// KioskIncome returns break money income from kiosks on player's board.
func KioskIncome(p *Player) int { return kioskIncome(p) }

// MapIncome returns special map break money income (e.g. Caves storage, Park Restaurant).
func MapIncome(p *Player) int { return mapIncome(p) }

// TotalBreakIncome returns the player's total expected break money income.
func TotalBreakIncome(p *Player) int {
	if p == nil {
		return 0
	}
	return appealIncome(p.Appeal) + kioskIncome(p) + mapIncome(p) + p.Income
}

// HandLimit returns the player's break hand-size limit (3, 5, or 6).
func HandLimit(p *Player) int { return handLimit(p) }

// ActionStrengths returns the effective printed strength of each action slot (accounting for constriction).
func ActionStrengths(p *Player) []int { return actionStrengths(p) }

// ActionSlotPower returns the effective strength and upgraded status for an action kind.
func ActionSlotPower(p *Player, kind string) (int, bool) { return action(p, kind) }

// StartingActionCard returns (effectiveStrength, upgraded, variant) for an action kind.
func StartingActionCard(s *State, p *Player, kind string) (int, bool, int) {
	return s.startingActionCard(p, kind)
}

// EffectiveAction returns (strength, upgraded) considering active hypnosis/borrowing rules.
func EffectiveAction(s *State, p *Player, kind string) (int, bool) {
	return s.effectiveAction(p, kind)
}

// NextDonationCost returns the player's current donation money cost (after sponsor discount),
// or -1 if donations are unavailable.
func NextDonationCost(s *State, p *Player) int {
	cost, err := s.playerDonationCost(p)
	if err != nil {
		return -1
	}
	return max(0, cost-s.associationDonationDiscount(p))
}

// SponsorLevelDiscount returns the player's active sponsor level discount.
func SponsorLevelDiscount(p *Player) int { return sponsorLevelDiscount(p) }

// WorkerCost returns how many workers are needed to place on an association task (0 if blocked/full).
func WorkerCost(p *Player, kind string) int { return workerCost(p, kind) }

// VenomCards returns action kinds currently carrying a venom token on player's row.
func VenomCards(p *Player) []string { return venomCards(p) }

// HarborAvailable reports whether Commercial Harbor discard-for-money is currently usable.
func HarborAvailable(s *State, p *Player) bool { return s.harborAvailable(p) }

// ActionDraftCardInfo parses a marine action draft card ID ("animals_1" .. "sponsors_4").
func ActionDraftCardInfo(id string) (ActionCard, bool) { return actionDraftCard(id) }

// ActionDraftViewFor returns the viewer-scoped ActionDraftView (nil if not in actionDraft).
func ActionDraftViewFor(s *State, viewer int) *ActionDraftView {
	if s == nil {
		return nil
	}
	return s.projectActionDraft(viewer)
}

// BoardReadOnly returns a read-only slice of hex cells for player's map (cached under fastclone).
// Callers MUST NOT mutate the returned slice.
func BoardReadOnly(p *Player) []Cell { return boardReadOnly(p) }

// MapDefinitionFor looks up a map definition by ID ("0", "A", "1".."8", "1a".."8a", "9".."14", "T1").
func MapDefinitionFor(id string) (MapDefinition, bool) { return mapDefinition(id) }

// MapForPlayer returns the player's resolved MapDefinition (defaults to map "0").
func MapForPlayer(p *Player) MapDefinition { return mapFor(p) }

// MapDefinitionForPlayer is an alias for MapForPlayer for clarity.
func MapDefinitionForPlayer(p *Player) MapDefinition { return mapFor(p) }

// MapSpecialForPlayer returns the parsed MapSpecial configuration for the player's map.
func MapSpecialForPlayer(p *Player) MapSpecial { return specialFor(p) }

// LiveTerrain returns the effective terrain ("land", "water", "rock", etc.) of cell c on player's board.
func LiveTerrain(p *Player, c Cell) string { return liveTerrain(p, c) }

// ActionUpgradeLimit returns the maximum number of upgradable action cards (5 on Map 11 unless legacy cap, else 4).
func ActionUpgradeLimit(s *State, p *Player) int {
	if p != nil && p.MapID == "11" && (s == nil || !s.LegacyMap11UpgradeCap) {
		return 5
	}
	return 4
}

// EffectiveEnclosureSize returns effective capacity of an enclosure (handling Park/sponsor overrides).
func EffectiveEnclosureSize(p *Player, b Enclosure) int { return effectiveEnclosureSize(p, b) }

// EnclosureLoad returns currently occupied capacity in a special enclosure.
func EnclosureLoad(e Enclosure) int { return enclosureLoad(e) }

// SpecialFamily maps a special building kind to its accommodation family ("aquarium", "reptile", etc.).
func SpecialFamily(kind string) string { return specialFamily(kind) }

// AnimalTerrainSatisfied checks whether an enclosure's cells satisfy an animal's water/rock adjacency.
func AnimalTerrainSatisfied(p *Player, cells []Hex, a AnimalFacts) bool {
	return animalTerrainSatisfied(p, cells, a)
}

// ValidateBuildTerrain validates terrain, Build-II restriction, connectivity, and overlap rules.
func ValidateBuildTerrain(p *Player, cells []Hex, upgraded, disconnected, terrainAllowed bool) error {
	return validateBuildTerrain(p, cells, upgraded, disconnected, terrainAllowed)
}

// OrdinaryBuildingTermsPreview checks legality and computes (key, moneyPrice, terrainCovered, err) for a building.
func OrdinaryBuildingTermsPreview(p *Player, r *Resolution, b Building) (key string, price, terrain int, err error) {
	return ordinaryBuildingTerms(p, r, b)
}

// MarineExtraBuildingTerms returns the extra building (kind, price) if active on a marine build resolution.
func MarineExtraBuildingTerms(r *Resolution) (kind string, price int, err error) {
	return marineExtraBuildingTerms(r)
}

// NextBuildingID returns the next sequential building ID for player.
func NextBuildingID(p *Player) int { return nextBuildingID(p) }

// AnimalConditions checks whether player satisfies an animal's icon/partner/reputation prerequisites.
func AnimalConditions(s *State, p *Player, a AnimalFacts) error { return s.animalConditions(p, a) }

// AnimalConditionsSatisfied reports whether player satisfies an animal's prerequisites.
func AnimalConditionsSatisfied(s *State, p *Player, a AnimalFacts) bool {
	return s.animalConditions(p, a) == nil
}

// AnimalHasHousing checks whether player currently has valid existing housing (standard, special, or flock).
func AnimalHasHousing(s *State, p *Player, d Definition) bool { return s.animalHasHousing(p, d) }

// AnimalAdmissionQuote returns the live discounted admission price for an animal card.
func AnimalAdmissionQuote(s *State, p *Player, d Definition, r *Resolution, from int) (LiveCardNumber, error) {
	return s.animalAdmissionValue(p, d, r, from)
}

// AnimalAdmissionCost returns the effective money cost to play animal d (from=-1 for hand, 0..5 for display slot)
// and whether the admission quote succeeded.
func AnimalAdmissionCost(s *State, p *Player, d Definition, from int) (int, bool) {
	if s == nil || p == nil {
		return 0, false
	}
	power, up, variant := s.startingActionCard(p, "animals")
	r := &Resolution{Player: p.ID, Action: "animals", Power: power, Upgraded: up, Variant: variant, Phase: "main", Remaining: 1}
	quote, err := s.animalAdmissionValue(p, d, r, from)
	if err != nil {
		return 0, false
	}
	return quote.Current, true
}

// SponsorRequirementsSatisfied reports whether player meets sponsor d's icon/track/building requirements.
func SponsorRequirementsSatisfied(s *State, p *Player, d Definition) bool {
	return s.sponsorRequirements(p, d) == nil
}

// EffectiveSponsorLevel returns the effective sponsor play level after player's sponsor level discounts.
func EffectiveSponsorLevel(p *Player, d Definition) int { return effectiveSponsorLevel(p, d) }

// FreeAnimalSpace tests freeing an animal's housing slot on a caller-owned Player copy (used for release/migration).
func FreeAnimalSpace(s *State, p *Player, d Definition, ordinary int, sourceAlloc map[int]int, exclude int) error {
	return s.freeAnimalSpace(p, d, ordinary, sourceAlloc, exclude)
}

// AnimalProgramAllowed checks resolution-scoped animal program restrictions.
func AnimalProgramAllowed(s *State, d Definition) error { return s.animalProgram(d) }

// WazaAnimalAllowed checks WAZA size/type restrictions.
func WazaAnimalAllowed(p *Player, a AnimalFacts) error { return wazaAnimalAllowed(p, a) }

// AdmitAnimalPreview tests animal admission legality on a caller-owned cloned sandbox state.
func AdmitAnimalPreview(s *State, c Command) error { return s.admitAnimal(c) }

// AdmitSponsorPreview tests sponsor admission legality on a caller-owned cloned sandbox state.
func AdmitSponsorPreview(s *State, c Command) error { return s.admitSponsor(c) }

// SponsorEffects returns parsed SponsorEffect definitions for a sponsor card.
func SponsorEffects(d Definition) ([]SponsorEffect, error) { return sponsorEffects(d) }

// SponsorEffectsParsed is an alias for SponsorEffects.
func SponsorEffectsParsed(d Definition) ([]SponsorEffect, error) { return sponsorEffects(d) }

// SponsorEffectWhen returns the timing string ("immediate", "continuous", "break", "end", etc.).
func SponsorEffectWhen(e SponsorEffect) string { return e.when() }

// SponsorEffectEvent returns the parsed trigger struct for triggered sponsor effects.
func SponsorEffectEvent(e SponsorEffect) SponsorTrigger { return e.event() }

// SponsorModifiers returns active sponsor effects matching op for player.
func SponsorModifiers(s *State, p *Player, op string) []SponsorEffect {
	return s.sponsorModifiers(p, op)
}

// SponsorModifiersPreview is an alias for SponsorModifiers.
func SponsorModifiersPreview(s *State, p *Player, op string) []SponsorEffect {
	return s.sponsorModifiers(p, op)
}

// EvaluateMetric evaluates a project or endgame scoring metric for player.
func EvaluateMetric(s *State, player int, m Metric) (int, error) { return s.metric(player, m) }

// MetricValue is an alias for EvaluateMetric.
func MetricValue(s *State, player int, m Metric) (int, error) { return s.metric(player, m) }

// ProjectAssociationOptions returns legal project tiers per project ID for viewer.
func ProjectAssociationOptions(s *State, viewer int) map[string][]int {
	return s.projectAssociationProjectOptions(viewer)
}

// AssociationProjectOptions is an alias for ProjectAssociationOptions.
func AssociationProjectOptions(s *State, viewer int) map[string][]int {
	return s.projectAssociationProjectOptions(viewer)
}

// AssociationUniversityOptions returns currently available university tile targets for player.
func AssociationUniversityOptions(s *State, p *Player) []string {
	return s.associationUniversityOptions(p)
}

// AssociationPartnerOptions returns currently available partner zoo targets for player.
func AssociationPartnerOptions(s *State, p *Player) []string {
	return s.associationPartnerOptions(p)
}

// CheckSupportWithSubstitutions checks project support legality using optional bonus/token substitutions.
func CheckSupportWithSubstitutions(s *State, player int, id string, tier int, animal string, bonus bool, sources []string) (SupportPlan, error) {
	return s.checkSupportWithSubstitutions(player, id, tier, animal, bonus, sources)
}

// ProjectedFinalScore computes zero-leakage known endgame BGA score (own objectives + played sponsors + delayed scoring).
func ProjectedFinalScore(s *State, who int, known map[string]bool) float64 {
	if s == nil || who < 0 || who >= len(s.Players) {
		return 0
	}
	return strategyFinalValue(s, &s.Players[who], known)
}

// CompleteActionCardPreview applies the mandatory action card slide to slot 1 on a caller-owned cloned sandbox state.
func CompleteActionCardPreview(s *State, who int, actionKind string) error {
	return s.completeActionCard(&Resolution{Player: who, Action: actionKind})
}

// StrategyCandidatesFor exposes the engine's bounded candidate generator (useful for nested effect inputs).
func StrategyCandidatesFor(s *State, who int) []Command { return strategyCandidates(s, who) }

// StrategyInputsFor exposes candidate choices for an active EffectInput.
func StrategyInputsFor(s *State, p *Player, in *EffectInput) []Command {
	return strategyInputs(s, p, in)
}

// StrategyAnimalsFor exposes animal admission candidate commands.
func StrategyAnimalsFor(s *State, p *Player) []Command { return strategyAnimals(s, p) }

// StrategySponsorsFor exposes sponsor admission candidate commands.
func StrategySponsorsFor(s *State, p *Player) []Command { return strategySponsors(s, p) }

// StrategyAssociationCommandsFor exposes association task candidate commands.
func StrategyAssociationCommandsFor(s *State, p *Player) []Command {
	return strategyAssociationCommands(s, p)
}

// StrategyAnimalAllocationsFor exposes special-enclosure capacity allocations for an animal.
func StrategyAnimalAllocationsFor(p *Player, d Definition, existing bool, exclude int) []map[int]int {
	return strategyAnimalAllocations(p, d, existing, exclude)
}

// StrategyAnimalSourcesFor exposes release/migration housing source options for an animal.
func StrategyAnimalSourcesFor(s *State, p *Player, d Definition, exclude int) []Command {
	return strategyAnimalSources(s, p, d, exclude)
}

// StrategyLabelFor renders a Chinese human-readable label for a command.
func StrategyLabelFor(s *State, c Command) string { return strategyLabel(s, c) }

// TrainingLabelFor renders the standard Chinese label for a token/action/tag ID.
func TrainingLabelFor(id string) string { return trainingLabel(id) }

// EffectLabelFor renders the standard Chinese label for a RuntimeEffect.
func EffectLabelFor(e RuntimeEffect) string { return effectLabel(e) }

// ContinentTags returns a copy of the 5 canonical continent tags.
func ContinentTags() []string { return slices.Clone(continentTags) }

// HexDirections returns a copy of the 6 axial hex neighbor directions.
func HexDirections() []Hex { return slices.Clone(directions) }
