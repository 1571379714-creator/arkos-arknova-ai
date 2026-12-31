package heuristicv2

import (
	"encoding/binary"
	"math"
	"sort"

	"arknova.training/internal/game"
)

// fnv64Hasher is a zero-allocation deterministic 64-bit FNV-1a streaming hasher
// used for exhaustive post-action dominance fingerprinting (S01).
type fnv64Hasher struct {
	h uint64
}

func newFNV64() fnv64Hasher {
	return fnv64Hasher{h: 14695981039346656037}
}

func (f *fnv64Hasher) byte(b byte) {
	f.h ^= uint64(b)
	f.h *= 1099511628211
}

func (f *fnv64Hasher) bytes(p []byte) {
	f.u64(uint64(len(p)))
	for _, b := range p {
		f.h ^= uint64(b)
		f.h *= 1099511628211
	}
}

// rawJSON normalizes empty json.RawMessage and literal "null" equivalently so
// Clone (json or fastclone) never perturbs DomKey on unset json.RawMessage fields.
func (f *fnv64Hasher) rawJSON(p []byte) {
	if len(p) == 0 || (len(p) == 4 && p[0] == 'n' && p[1] == 'u' && p[2] == 'l' && p[3] == 'l') {
		f.byte(0)
		return
	}
	f.byte(1)
	f.bytes(p)
}

func (f *fnv64Hasher) bool(v bool) {
	if v {
		f.byte(1)
	} else {
		f.byte(0)
	}
}

func (f *fnv64Hasher) int(v int) {
	f.u64(uint64(v))
}

func (f *fnv64Hasher) u64(v uint64) {
	var buf [8]byte
	binary.LittleEndian.PutUint64(buf[:], v)
	for _, b := range buf {
		f.h ^= uint64(b)
		f.h *= 1099511628211
	}
}

func (f *fnv64Hasher) str(s string) {
	f.u64(uint64(len(s)))
	for i := 0; i < len(s); i++ {
		f.h ^= uint64(s[i])
		f.h *= 1099511628211
	}
}

func (f *fnv64Hasher) tag(name string) {
	f.byte(0xFE)
	f.str(name)
}

func (f *fnv64Hasher) strSliceOrdered(xs []string) {
	f.int(len(xs))
	for _, x := range xs {
		f.str(x)
	}
}

func (f *fnv64Hasher) strSliceSorted(xs []string) {
	f.int(len(xs))
	if len(xs) == 0 {
		return
	}
	cp := make([]string, len(xs))
	copy(cp, xs)
	sort.Strings(cp)
	for _, x := range cp {
		f.str(x)
	}
}

// strSliceKnownSorted hashes a multiset of card IDs where known cards keep
// their identities (order-independent) and unknown/dummy cards collapse to an
// anonymous count so dummy-ID assignment never affects DomKey.
func (f *fnv64Hasher) strSliceKnownSorted(xs []string, known map[string]bool) {
	f.int(len(xs))
	if len(xs) == 0 {
		return
	}
	vis := make([]string, 0, len(xs))
	unk := 0
	for _, id := range xs {
		if id != "" && known[id] {
			vis = append(vis, id)
		} else if id != "" {
			unk++
		} else {
			vis = append(vis, "")
		}
	}
	sort.Strings(vis)
	f.int(unk)
	for _, id := range vis {
		f.str(id)
	}
}

func (f *fnv64Hasher) strSliceKnownOrdered(xs []string, known map[string]bool) {
	f.int(len(xs))
	for _, id := range xs {
		if id == "" {
			f.byte(0)
		} else if known[id] {
			f.byte(1)
			f.str(id)
		} else {
			f.byte(2)
		}
	}
}

func (f *fnv64Hasher) intSlice(xs []int) {
	f.int(len(xs))
	for _, x := range xs {
		f.int(x)
	}
}

func (f *fnv64Hasher) intSliceSorted(xs []int) {
	f.int(len(xs))
	if len(xs) == 0 {
		return
	}
	cp := make([]int, len(xs))
	copy(cp, xs)
	sort.Ints(cp)
	for _, x := range cp {
		f.int(x)
	}
}

func (f *fnv64Hasher) mapStrInt(m map[string]int) {
	f.int(len(m))
	if len(m) == 0 {
		return
	}
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		f.str(k)
		f.int(m[k])
	}
}

func (f *fnv64Hasher) mapStrBool(m map[string]bool) {
	f.int(len(m))
	if len(m) == 0 {
		return
	}
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		f.str(k)
		f.bool(m[k])
	}
}

func (f *fnv64Hasher) mapStrStr(m map[string]string) {
	f.int(len(m))
	if len(m) == 0 {
		return
	}
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		f.str(k)
		f.str(m[k])
	}
}

func (f *fnv64Hasher) mapStrStrSlice(m map[string][]string, sortedVals bool) {
	f.int(len(m))
	if len(m) == 0 {
		return
	}
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		f.str(k)
		if sortedVals {
			f.strSliceSorted(m[k])
		} else {
			f.strSliceOrdered(m[k])
		}
	}
}

func (f *fnv64Hasher) mapStrStrSliceCounts(m map[string][]string) {
	f.int(len(m))
	if len(m) == 0 {
		return
	}
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		f.str(k)
		f.int(len(m[k]))
	}
}

func (f *fnv64Hasher) choice(c game.Choice) {
	f.int(c.Player)
	f.str(c.Kind)
	f.int(c.Count)
	f.str(c.Reason)
}

func (f *fnv64Hasher) choices(xs []game.Choice) {
	f.int(len(xs))
	for _, c := range xs {
		f.choice(c)
	}
}

func (f *fnv64Hasher) actionCard(a game.ActionCard) {
	f.bool(a.Venom)
	f.bool(a.Constricted)
	f.str(a.Kind)
	f.bool(a.Upgraded)
	f.int(a.Variant)
}

func (f *fnv64Hasher) amountExpr(e *game.AmountExpression) {
	if e == nil {
		f.byte(0)
		return
	}
	f.byte(1)
	f.str(e.Type)
	f.str(e.Tag)
	f.int(e.Divisor)
	f.amountExpr(e.Metric)
}

func (f *fnv64Hasher) sponsorCondition(c game.SponsorCondition) {
	f.str(c.Op)
	f.rawJSON(c.Left)
	f.int(c.Right)
	f.str(c.Terrain)
	f.str(c.Kind)
}

func (f *fnv64Hasher) sponsorEffect(e *game.SponsorEffect) {
	if e == nil {
		f.byte(0)
		return
	}
	f.byte(1)
	f.str(e.Op)
	f.rawJSON(e.Trigger)
	f.str(e.Resource)
	f.str(e.Target)
	f.rawJSON(e.Count)
	f.int(len(e.Conditions))
	for _, c := range e.Conditions {
		f.sponsorCondition(c)
	}
	f.mapStrInt(e.Resources)
	f.int(len(e.Compute))
	if len(e.Compute) > 0 {
		keys := make([]string, 0, len(e.Compute))
		for k := range e.Compute {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			f.str(k)
			f.rawJSON(e.Compute[k])
		}
	}
	f.int(len(e.Gains))
	for i := range e.Gains {
		f.sponsorEffect(&e.Gains[i])
	}
	f.str(e.Building)
	f.int(e.MaxCards)
	f.int(e.MoneyPerCard)
	f.int(e.Draw)
	f.int(e.Keep)
	f.rawJSON(e.Reveal)
	f.str(e.SizeClass)
	f.int(e.Strength)
	f.int(e.PlacementRepeat)
}

func (f *fnv64Hasher) runtimeEffect(e game.RuntimeEffect) {
	if e.Owner == nil {
		f.byte(0)
	} else {
		f.byte(1)
		f.int(*e.Owner)
	}
	f.sponsorEffect(e.Sponsor)
	f.str(e.ID)
	f.str(e.Source)
	f.str(e.Op)
	f.str(e.Resource)
	f.int(e.Amount)
	f.str(e.Tag)
	f.int(len(e.Children))
	for _, ch := range e.Children {
		f.runtimeEffect(ch)
	}
	f.amountExpr(e.Formula)
}

func (f *fnv64Hasher) resolution(r *game.Resolution, who int, known map[string]bool) {
	if r == nil {
		f.byte(0)
		return
	}
	f.byte(1)
	if r.Borrow == nil {
		f.byte(0)
	} else {
		f.byte(1)
		f.int(r.Borrow.Actor)
		f.int(r.Borrow.Owner)
		f.str(r.Borrow.Source)
		f.int(r.Borrow.Slot)
		f.actionCard(r.Borrow.Card)
		f.int(r.Borrow.BasePower)
	}
	f.bool(r.ReconstructionOpenedFullZoo)
	f.bool(r.SponsorDiscountAvailable)
	f.int(r.CardsDiscard)
	f.bool(r.SponsorMoneyBonusUsed)
	f.bool(r.SponsorExtraUsed)
	f.str(r.SponsorWindow)
	f.str(r.SponsorMode)
	f.bool(r.SponsorMainStarted)
	f.bool(r.AnimalWaiver)
	if r.Player == who {
		f.strSliceKnownSorted(r.ProofHand, known)
	} else {
		f.int(len(r.ProofHand))
	}
	f.int(r.Variant)
	f.int(r.TerrainCovered)
	f.bool(r.ExtraBuildingDone)
	f.bool(r.SmallProgramAtStart)
	f.str(r.SmallProgramStep)
	f.strSliceOrdered(r.AnimalsPlayed)
	f.bool(r.EngineerOffered)
	f.mapStrBool(r.BuildingTriggers)
	f.str(r.RepeatAction)
	f.bool(r.RepeatX)
	f.choices(r.ReturnPending)
	f.strSliceOrdered(r.Migrated)
	f.bool(r.HarborOffered)
	f.int(r.MigrationDestination)
	f.int(r.Player)
	f.str(r.Action)
	f.int(r.Power)
	f.bool(r.Upgraded)
	f.int(r.Remaining)
	f.int(r.Played)
	f.str(r.Phase)
	f.int(r.Serial)
	f.int(len(r.Groups))
	for _, grp := range r.Groups {
		f.int(len(grp))
		for _, eff := range grp {
			f.runtimeEffect(eff)
		}
	}
	f.int(len(r.After))
	for _, eff := range r.After {
		f.runtimeEffect(eff)
	}
	if r.Input == nil {
		f.byte(0)
	} else if r.Player == who {
		f.byte(1)
		f.strSliceOrdered(r.Input.CopyTrail)
		f.str(r.Input.Kind)
		f.str(r.Input.Source)
		f.strSliceKnownOrdered(r.Input.Cards, known)
		f.int(r.Input.Count)
	} else {
		f.byte(2)
	}
	f.strSliceOrdered(r.Tasks)
	f.bool(r.Closed)
	f.bool(r.Donated)
	f.bool(r.AutoDonate)
	f.int(r.BreakIndex)
}

func (f *fnv64Hasher) player(p *game.Player, isSelf bool, ended bool, known map[string]bool) {
	f.int(p.TurnsTaken)
	f.mapStrBool(p.BuiltSpecialFamilies)
	f.strSliceSorted(p.Camouflages)
	f.strSliceSorted(p.ClaimedContinents)
	f.strSliceSorted(p.Rescued)
	f.mapStrStr(p.SponsorChoices)
	f.mapStrInt(p.CardTokens)
	f.strSliceSorted(p.BonusTiles)
	f.strSliceSorted(p.UsedBonusTiles)
	f.intSliceSorted(p.ConservationClaims)
	f.mapStrInt(p.Multipliers)
	f.intSliceSorted(p.DevelopmentClaims)
	f.mapStrInt(p.AssociationWorkers)
	if isSelf || ended {
		f.strSliceSorted(p.Stored)
	} else {
		f.int(len(p.Stored))
	}
	f.bool(p.DiscardBoostUnlocked)
	f.bool(p.DiscardBoostUsed)
	if isSelf || ended {
		f.mapStrStrSlice(p.Tucked, true)
	} else {
		f.mapStrStrSliceCounts(p.Tucked)
	}
	f.bool(p.HarborUsed)
	if isSelf || ended {
		f.strSliceSorted(p.Pouch)
	} else {
		f.int(len(p.Pouch))
	}
	f.str(p.MapID)
	f.int(len(p.Supports))
	for _, sup := range p.Supports {
		f.str(sup.ID)
		f.str(sup.Row)
		f.int(sup.Tier)
		f.str(sup.Tag)
	}
	f.int(p.ID)
	f.str(p.Name)
	f.int(p.Money)
	f.int(p.Appeal)
	f.int(p.Conservation)
	f.int(p.Reputation)
	// Whitelist exclusion #4: exclude ONLY viewer's own X so S01 dominance can
	// prove identical full state with strictly higher p.X dominates lower p.X.
	if !isSelf {
		f.int(p.X)
	}
	f.int(p.Workers)
	f.int(p.Available)
	f.mapStrInt(p.Used)
	f.int(len(p.Actions))
	for _, a := range p.Actions {
		f.actionCard(a)
	}
	if isSelf || ended {
		f.strSliceKnownSorted(p.Hand, known)
	} else {
		f.int(len(p.Hand))
	}
	f.strSliceOrdered(p.Played)
	f.int(len(p.Enclosures))
	for _, enc := range p.Enclosures {
		f.mapStrInt(enc.Spaces)
		f.int(enc.ID)
		f.int(len(enc.Cells))
		for _, cell := range enc.Cells {
			f.int(cell.Q)
			f.int(cell.R)
		}
		f.str(enc.Animal)
		f.str(enc.Kind)
	}
	f.strSliceSorted(p.Partners)
	f.strSliceSorted(p.Universities)
	f.strSliceSorted(p.Claimed)
	f.strSliceSorted(p.Bonuses)
	f.int(p.Income)
	f.int(p.Discount)
	f.int(p.Score)
	if isSelf || ended {
		f.strSliceKnownSorted(p.Objectives, known)
	} else {
		f.int(len(p.Objectives))
	}
}

// DomKey computes an exhaustive deterministic 64-bit FNV-1a fingerprint over
// ALL non-hidden fields of State, every Player, Resolution, and ResolutionStack.
//
// Strictly excluded whitelist (4 fields ONLY, per Arkos-H2 §4 M4 & A-P1-1):
//  1. State.Messages
//  2. State.Seed
//  3. State.InformationVersion
//  4. State.Players[who].X
//
// Hidden card pools (Deck, Discard, ObjectiveDeck, ObjectiveDiscard, UnusedProjects,
// opponent private Hand/Objectives/Pouch/Tucked/Stored, and !knownCards new draws)
// are hashed by anonymous count rather than placeholder identity, guaranteeing both
// zero dark-information leakage and dummy-ID invariance.
func DomKey(s *game.State, who int, known map[string]bool) uint64 {
	if s == nil {
		return 0
	}
	f := newFNV64()
	ended := s.Phase == "ended"

	f.int(s.InitialReputation)
	f.bool(s.LegacyMap11UpgradeCap)
	if s.ActionDraft == nil {
		f.byte(0)
	} else {
		d := s.ActionDraft
		f.byte(1)
		f.int(d.Round)
		f.int(len(d.Submitted))
		for _, b := range d.Submitted {
			f.bool(b)
		}
		f.int(len(d.Pool))
		f.int(len(d.Packets))
		for i, pkt := range d.Packets {
			if i == who {
				f.strSliceSorted(pkt)
			} else {
				f.int(len(pkt))
			}
		}
		f.int(len(d.Kept))
		for i, kt := range d.Kept {
			if i == who {
				f.strSliceSorted(kt)
			} else {
				f.int(len(kt))
			}
		}
		f.int(len(d.Required))
		for i, rq := range d.Required {
			if i == who {
				f.strSliceSorted(rq)
			} else {
				f.int(len(rq))
			}
		}
		f.int(len(d.Final))
		for i, fn := range d.Final {
			if i == who {
				f.strSliceSorted(fn)
			} else {
				f.int(len(fn))
			}
		}
	}
	f.bool(s.VenomRemovedOwn)
	f.bool(s.VenomSettled)
	f.bool(s.ConfirmationEnabled)
	f.bool(s.AwaitingConfirmation)
	// Whitelist excluded: s.InformationVersion
	f.mapStrStrSlice(s.BonusTiles, true)
	f.mapStrInt(s.DisplayMarks)
	f.int(len(s.UnusedProjects))
	f.int(len(s.ResolutionStack))
	for _, frame := range s.ResolutionStack {
		f.resolution(frame, who, known)
	}
	// GameOptions
	f.str(s.Options.PlayMode)
	f.str(s.Options.RulesProfile)
	f.bool(s.Options.Peaceful)
	f.str(s.Options.Ruleset)
	f.str(s.Options.ActionCards)
	f.strSliceSorted(s.Options.PromoPacks)
	f.str(s.Options.MapMode)
	f.strSliceOrdered(s.Options.Maps)
	f.strSliceSorted(s.Options.MapPool)
	f.bool(s.Options.AllowDuplicateMaps)

	f.str(s.Exercise)
	f.str(s.Ruleset)
	f.int(len(s.ObjectiveDeck))
	f.int(len(s.ObjectiveDiscard))
	f.int(len(s.ScoreDetails))
	for _, sd := range s.ScoreDetails {
		f.int(sd.Appeal)
		f.int(sd.Player)
		f.str(sd.ID)
		f.str(sd.Key)
		f.int(sd.Metric)
		f.int(sd.Conservation)
		f.mapStrBool(sd.Checks)
	}
	f.resolution(s.Resolution, who, known)
	f.int(s.Version)
	// Whitelist excluded: s.Seed
	f.int(s.Turn)
	f.int(s.Active)
	f.str(s.Phase)
	f.int(len(s.Players))
	for i := range s.Players {
		f.player(&s.Players[i], i == who, ended, known)
	}
	f.int(len(s.Deck))
	f.int(len(s.Discard))
	f.strSliceKnownOrdered(s.Display, known)
	f.int(s.Break)
	f.int(s.BreakLimit)
	f.int(s.Round)
	f.int(s.FinalLeft)
	f.bool(s.FinalTriggered)
	f.int(s.FinalTriggerTurn)
	f.bool(s.ObjectivesChosen)
	f.bool(s.InBreak)
	f.int(len(s.Projects))
	for _, proj := range s.Projects {
		f.str(proj.Row)
		f.str(proj.ID)
		f.str(proj.Name)
		f.str(proj.Tag)
		f.intSlice(proj.Thresholds)
		f.intSlice(proj.Rewards)
		f.intSlice(proj.Occupied)
	}
	f.intSlice(s.Donations)
	// Whitelist excluded: s.Messages
	f.choices(s.Pending)
	f.strSliceKnownOrdered(s.Revealed, known)

	return f.h
}

// isBoostPrePrunable rejects ONLY rule-certain redundant X boosts before Apply.
// All other X boosts are verified authoritatively through Apply + DomKey.
func isBoostPrePrunable(s *game.State, p *game.Player, c game.Command) bool {
	if c.Boost < 0 || c.Boost > p.X || c.Boost > 5 {
		return true
	}
	if c.Mode == "x" && c.Boost > 0 {
		return true
	}
	if c.Boost == 0 {
		return false
	}
	basePower, up, variant := game.StartingActionCard(s, p, c.Action)
	switch c.Action {
	case "cards":
		if c.Mode == "snap" {
			need := 5
			if up {
				need = 3
			}
			if variant == 3 {
				need = 3
				if up {
					need = 2
					if len(c.Slots) >= 2 {
						need = 5
					}
				}
			}
			minBoost := max(0, need-basePower)
			return c.Boost != minBoost
		}
		// Cards draw table clamps at min(5, power); strength > 5 has zero effect.
		if basePower+c.Boost > 5 {
			return true
		}
	case "animals":
		// Animals power thresholds cap at 5 (slot 5 / waiver / rep bonus).
		if basePower+c.Boost > 5 {
			return true
		}
	}
	return false
}

// TempoProfile captures unified 2-4P / Base+Marine race, break, and horizon metrics
// without hardcoding 2P turn counts or BreakLimit=9.
type TempoProfile struct {
	NPlayers     int
	TurnsTaken   int
	EstRemTurns  float64 // expected remaining own turns
	EstRemBreaks float64 // expected remaining breaks before end
	OppDriftVP   float64 // calibrated 1-turn average VP drift for Layer-2 zero-sum invariance
	Progress     float64 // [0, 1] overall game completion fraction
	Urgency      float64 // [0, 1] endgame race urgency
	BreakDist    int     // remaining break steps until break triggers
	BreakRatio   float64 // [0, 1] break bar fullness
	MinGapToEnd  int     // smallest (ConservationThreshold - Appeal) among all players
	OwnGapToEnd  int
	BestOppGap   int
	PhaseBucket  int // 0=early, 1=mid, 2=late
	IsEndgame    bool
}

// ComputeTempo builds a principled, 2-4P and Base/Marine aware tempo profile.
// When T4 empirical priors from Arkos 2.2 are loaded (non-zero), callers may
// refine EstRemTurns/EstRemBreaks/OppDriftVP with T4 lookups.
func ComputeTempo(s *game.State, who int) TempoProfile {
	tp := TempoProfile{
		NPlayers:    max(1, len(s.Players)),
		MinGapToEnd: 200,
		OwnGapToEnd: 200,
		BestOppGap:  200,
	}
	if s == nil || who < 0 || who >= len(s.Players) {
		return tp
	}
	me := &s.Players[who]
	tp.TurnsTaken = me.TurnsTaken
	tp.BreakDist = max(0, s.BreakLimit-s.Break)
	if s.BreakLimit > 0 {
		tp.BreakRatio = clampF(float64(s.Break)/float64(s.BreakLimit), 0, 1)
	}

	for i := range s.Players {
		q := &s.Players[i]
		gap := game.ConservationThreshold(q.Conservation) - q.Appeal
		if gap < tp.MinGapToEnd {
			tp.MinGapToEnd = gap
		}
		if i == who {
			tp.OwnGapToEnd = gap
		} else if gap < tp.BestOppGap {
			tp.BestOppGap = gap
		}
	}

	// Expected full-game own turns scale smoothly with player count and ruleset:
	// 2P ~30-34 turns, 3P ~26-29 turns, 4P ~22-26 turns (1P solo: 27-turn race).
	expectedTotalTurns := 32.0
	switch tp.NPlayers {
	case 1:
		expectedTotalTurns = 27.0
	case 2:
		expectedTotalTurns = 31.5
		if s.Ruleset == "base" {
			expectedTotalTurns = 33.5
		}
	case 3:
		expectedTotalTurns = 27.5
		if s.Ruleset == "base" {
			expectedTotalTurns = 29.0
		}
	default:
		expectedTotalTurns = 24.0
		if s.Ruleset == "base" {
			expectedTotalTurns = 25.5
		}
	}

	// Estimate progress from both turn fraction and closest player's track crossing distance.
	turnFrac := clampF(float64(me.TurnsTaken)/expectedTotalTurns, 0, 1)
	gapFrac := clampF(1.0-float64(tp.MinGapToEnd)/114.0, 0, 1)
	tp.Progress = clampF(0.35*turnFrac+0.65*gapFrac, 0, 1)
	if s.FinalTriggered || s.Phase == "ended" || s.Phase == "scoring" {
		tp.Progress = 1.0
		tp.IsEndgame = true
	}

	// Remaining turns estimate blends turn budget and scoring velocity (~3.8-4.5 VP/turn).
	remByTurns := max(1.0, expectedTotalTurns-float64(me.TurnsTaken))
	vpPerTurn := 3.6 + 2.2*tp.Progress
	remByGap := max(1.0, float64(max(0, tp.MinGapToEnd))/vpPerTurn)
	if s.FinalTriggered {
		remByGap = 1.0
		remByTurns = 1.0
	}
	tp.EstRemTurns = clampF(0.4*remByTurns+0.6*remByGap, 1.0, 36.0)

	// Break frequency depends on BreakLimit (9/12/15 for 2P/3P/4P) and player count:
	// across n players, average break push per table round is roughly 1.3*n..1.6*n.
	breakLimit := float64(max(9, s.BreakLimit))
	turnsPerBreak := breakLimit / (1.35 * float64(tp.NPlayers))
	if tp.NPlayers == 1 {
		turnsPerBreak = 5.0
	}
	if s.FinalTriggered || s.Phase == "ended" {
		tp.EstRemBreaks = 0
	} else {
		fracToNext := float64(tp.BreakDist) / breakLimit
		if tp.EstRemTurns <= fracToNext*turnsPerBreak {
			tp.EstRemBreaks = 0.25 * (tp.EstRemTurns / max(0.5, fracToNext*turnsPerBreak))
		} else {
			tp.EstRemBreaks = 1.0 + max(0.0, (tp.EstRemTurns-fracToNext*turnsPerBreak)/max(1.5, turnsPerBreak))
		}
		tp.EstRemBreaks = clampF(tp.EstRemBreaks, 0, 6.0)
	}

	if tp.MinGapToEnd <= 22 || tp.EstRemTurns <= 5.5 || s.FinalTriggered {
		tp.Urgency = clampF(1.0-float64(max(0, tp.MinGapToEnd))/28.0, 0.45, 1.0)
	} else {
		tp.Urgency = clampF(tp.Progress*0.55, 0, 0.5)
	}
	if s.FinalTriggered {
		tp.Urgency = 1.0
	}

	if tp.Progress < 0.35 {
		tp.PhaseBucket = 0
	} else if tp.Progress < 0.72 {
		tp.PhaseBucket = 1
	} else {
		tp.PhaseBucket = 2
	}

	// Principled VP-equivalent 1-turn drift baseline (recalibrated by T4 once loaded):
	// an average turn advances VP-equivalent position by ~2.8 (early), ~4.0 (mid), ~5.2 (late).
	switch tp.PhaseBucket {
	case 0:
		tp.OppDriftVP = 2.8
	case 1:
		tp.OppDriftVP = 4.0
	default:
		tp.OppDriftVP = 5.2
	}
	return tp
}

// RaceDiscount computes Layer-2 public-resource competition discount gamma_race
// in {1.0, 0.78, 0.65} per Arkos-H2 §3.3 Invariant 5.
func RaceDiscount(s *game.State, who int, c game.Command) float64 {
	if s == nil || len(s.Players) <= 1 {
		return 1.0
	}
	// Contested public resources: snapping/playing from display, claiming public
	// conservation projects, or grabbing contested university/partner slots.
	if c.Action == "cards" && c.Mode == "snap" {
		if len(s.Players) >= 3 {
			return 0.65
		}
		return 0.78
	}
	if len(c.Tasks) > 0 {
		t := c.Tasks[0]
		if t.Kind == "project" {
			// Check whether the targeted tier is the top open tier on a public project.
			for _, proj := range s.Projects {
				if proj.ID == t.Target {
					if len(s.Players) >= 3 {
						return 0.65
					}
					return 0.78
				}
			}
		}
		if t.Kind == "university" || t.Kind == "partner" {
			return 0.78
		}
	}
	// Playing a display card on turn 2 can be sniped by opponents.
	if len(c.Cards) > 0 && (c.Action == "animals" || c.Action == "sponsors") {
		p := &s.Players[who]
		for _, id := range c.Cards {
			if !sliceContainsStr(p.Hand, id) && sliceContainsStr(s.Display, id) {
				if len(s.Players) >= 3 {
					return 0.65
				}
				return 0.78
			}
		}
	}
	return 1.0
}

// ObjectiveSatInfo tracks exact tier progress, saturation cap, and building
// relevance for one endgame objective card (S05).
type ObjectiveSatInfo struct {
	CardID          string
	CurrentMetric   int
	CurrentCP       int
	MaxCP           int
	NextTierMetric  int // 0 if already at MaxCP
	NextTierGainCP  int
	Saturated       bool
	WantsKiosk      bool
	WantsPavilion   bool
	WantsEmptyLand  bool
	WantsFullBorder bool
	WantsFullCover  bool
}

// InspectObjectiveSaturation evaluates every known objective held by who to
// determine exact current CP, ceiling CP, saturation, and whether extra
// kiosks/pavilions still advance any objective tier (S05, Q014/Q016 fix).
func InspectObjectiveSaturation(s *game.State, who int, known map[string]bool) []ObjectiveSatInfo {
	if s == nil || who < 0 || who >= len(s.Players) {
		return nil
	}
	p := &s.Players[who]
	out := make([]ObjectiveSatInfo, 0, len(p.Objectives))
	for _, id := range p.Objectives {
		if known != nil && !known[id] {
			continue
		}
		d, err := game.RulesDefinition(s.Ruleset, id)
		if err != nil || d.Kind != "endgame" {
			continue
		}
		res, err := s.EvaluateFinalCard(who, id)
		if err != nil {
			continue
		}
		info := ObjectiveSatInfo{
			CardID:        id,
			CurrentMetric: res.Metric,
			CurrentCP:     res.Conservation,
		}
		sc := d.Final.Scoring
		switch sc.Type {
		case "thresholds":
			for _, th := range sc.Thresholds {
				if th.Conservation > info.MaxCP {
					info.MaxCP = th.Conservation
				}
				if th.Minimum > res.Metric && (info.NextTierMetric == 0 || th.Minimum < info.NextTierMetric) {
					info.NextTierMetric = th.Minimum
					info.NextTierGainCP = th.Conservation - res.Conservation
				}
			}
		case "per_unit":
			if sc.Cap > 0 {
				info.MaxCP = sc.Cap
			} else {
				info.MaxCP = 4
			}
			if res.Conservation < info.MaxCP {
				info.NextTierMetric = res.Metric + 1
				info.NextTierGainCP = max(1, sc.ConservationEach)
			}
		case "board_objectives":
			for _, ob := range sc.Objectives {
				info.MaxCP += ob.Conservation
				if ob.Type == "every_border_buildable_hex_covered" {
					info.WantsFullBorder = true
				}
				if ob.Type == "every_buildable_hex_covered" {
					info.WantsFullCover = true
				}
			}
			if res.Conservation < info.MaxCP {
				info.NextTierMetric = 1
				info.NextTierGainCP = 1
			}
		default:
			info.MaxCP = max(4, res.Conservation)
		}
		info.Saturated = info.MaxCP > 0 && info.CurrentCP >= info.MaxCP

		// Tag building-specific objectives so S05 stops rewarding extra pavilions/kiosks
		// once saturated (e.g. #015 Camping/Picnic Area capped at 5 pairs = 4 CP).
		if !info.Saturated {
			switch d.Final.Metric.Type {
			case "min_building_counts":
				for _, bt := range d.Final.Metric.BuildingTypes {
					if bt == "kiosk" {
						info.WantsKiosk = true
					}
					if bt == "pavilion" {
						info.WantsPavilion = true
					}
				}
			case "empty_buildable_hexes":
				info.WantsEmptyLand = true
			}
		}
		out = append(out, info)
	}
	return out
}

// KioskPavilionSaturationPenalty returns a bounded S05 micro-penalty (in VP)
// when placing a redundant kiosk or pavilion that no longer advances any
// unsaturated objective and crowds the board (Q014 / Q016 fix).
func KioskPavilionSaturationPenalty(s *game.State, who int, known map[string]bool, kind string) float64 {
	if s == nil || who < 0 || who >= len(s.Players) {
		return 0
	}
	if kind != "kiosk" && kind != "pavilion" {
		return 0
	}
	p := &s.Players[who]
	kiosks, pavilions := 0, 0
	for _, b := range p.Enclosures {
		switch b.Kind {
		case "kiosk":
			kiosks++
		case "pavilion":
			pavilions++
		}
	}
	sats := InspectObjectiveSaturation(s, who, known)
	objNeedsKiosk := false
	objNeedsPavilion := false
	hasSaturatedPairObj := false
	for _, info := range sats {
		if info.WantsKiosk {
			objNeedsKiosk = true
		}
		if info.WantsPavilion {
			objNeedsPavilion = true
		}
		// Check if objective #015 (kiosk/pavilion pair) is saturated.
		if info.Saturated && info.CardID == "015" {
			hasSaturatedPairObj = true
		}
	}

	// Count remaining buildable plain hexes so crowding hurts more on tight boards.
	board := game.BoardReadOnly(p)
	occ := make(map[game.Hex]bool, len(p.Enclosures)*3)
	for _, b := range p.Enclosures {
		for _, h := range b.Cells {
			occ[h] = true
		}
	}
	freeLand := 0
	for _, c := range board {
		if c.Terrain == "land" && !occ[c.Hex] {
			freeLand++
		}
	}
	tightBoard := 0.0
	if freeLand <= 14 {
		tightBoard = float64(15-freeLand) * 0.08
	}

	if kind == "pavilion" {
		// Excess pavilions without an unsaturated pair objective crowd out enclosures (Q014/Q016).
		if hasSaturatedPairObj && pavilions >= 5 {
			return clampF(0.65+0.15*float64(pavilions-5)+tightBoard, 0, 1.8)
		}
		if !objNeedsPavilion && pavilions >= 3 {
			// Especially penalize extreme pavilion-spam with zero kiosks (Q014).
			imbalance := 0.0
			if kiosks == 0 && pavilions >= 4 {
				imbalance = 0.45
			}
			return clampF(0.30+0.18*float64(pavilions-3)+imbalance+tightBoard, 0, 1.8)
		}
		// Even with an unsaturated pair objective (#015), building pavilions far ahead of kiosks doesn't advance min(kiosks, pavilions).
		if objNeedsPavilion && pavilions > kiosks+1 {
			return clampF(0.45+0.15*float64(pavilions-kiosks-1)+tightBoard, 0, 1.4)
		}
	}
	if kind == "kiosk" {
		if hasSaturatedPairObj && kiosks >= 5 {
			return clampF(0.55+0.15*float64(kiosks-5)+tightBoard, 0, 1.5)
		}
		if !objNeedsKiosk && kiosks >= 5 {
			return clampF(0.35+0.12*float64(kiosks-5)+tightBoard, 0, 1.3)
		}
	}
	return 0
}

func clampF(v, lo, hi float64) float64 {
	if math.IsNaN(v) {
		return lo
	}
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func sliceContainsStr(xs []string, target string) bool {
	for _, x := range xs {
		if x == target {
			return true
		}
	}
	return false
}

// computeBoundedResidual evaluates the Path B zero-double-counting bounded relative residual:
//
//	res(k) = clamp(alpha * (scale*(nK - nRef) - (mK - mRef)), -clampVP, +clampVP)
//
// Unclamped, mK + res(k) == (1-alpha)*mK + alpha*scale*nK + const(ref), guaranteeing zero
// double-counting of Appeal/CP/Money while mathematically capping any neural outlier to +-clampVP.
func computeBoundedResidual(mK, mRef, nK, nRef, alpha, clampVP, scale float64) float64 {
	if alpha <= 0 || clampVP <= 0 {
		return 0
	}
	if scale <= 0 {
		scale = 1.0
	}
	raw := alpha * (scale*(nK-nRef) - (mK - mRef))
	return clampF(raw, -clampVP, clampVP)
}

// oppMaxBreakPushPublic computes an opponent's maximum 1-turn break push strictly from
// public action card positions and public X tokens (zero hidden-info access).
func oppMaxBreakPushPublic(opp *game.Player) int {
	if opp == nil {
		return 0
	}
	best := 0
	for i, ac := range opp.Actions {
		power := i + 1
		switch ac.Kind {
		case "sponsors":
			if power+opp.X > best {
				best = power + opp.X
			}
		case "cards":
			// Cards break push is 2 on slot 1-5 (exact 2 on standard draw/snap).
			if 2 > best {
				best = 2
			}
		}
	}
	return best
}

func oppActionPowerPublic(opp *game.Player, kind string) (power int, upgraded bool) {
	if opp == nil {
		return 0, false
	}
	for i, ac := range opp.Actions {
		if ac.Kind == kind {
			return i + 1, ac.Upgraded
		}
	}
	return 0, false
}

// computePublicOppThreatDelta quantifies strictly PUBLIC opponent threats & races between
// root and leaf (bounded in [-2.5, +2.5] VP, zero hidden-information access):
//   - (a) Live contested public conservation project tier races;
//   - (b) Contested high-value public Display cards inside opponent ReputationRange;
//   - (c) Imminent opponent Break-trigger vs own excess hand / forcing opponent excess discards;
//   - (d) Public opponent endgame crossing clock (oppGap <= 12).
//
// Strictly 0.0 in 1P solo or once root.FinalTriggered / leaf ended.
func computePublicOppThreatDelta(
	root, leaf *game.State,
	who int,
	cmd game.Command,
	known map[string]bool,
) float64 {
	if root == nil || leaf == nil || len(root.Players) <= 1 || who < 0 || who >= len(root.Players) {
		return 0
	}
	if root.FinalTriggered || leaf.Phase == "ended" || leaf.Phase == "exerciseComplete" {
		return 0
	}

	delta := 0.0
	nPlayers := len(root.Players)

	// (a) Contested open public Conservation Project tier races.
	for _, proj := range root.Projects {
		// Find highest open tier that viewer could legally support at root.
		myOpenTier := -1
		for t := 0; t < len(proj.Occupied); t++ {
			if proj.Occupied[t] == -1 {
				if _, err := root.CheckSupport(who, proj.ID, t, ""); err == nil {
					myOpenTier = t
					break
				}
			}
		}
		if myOpenTier < 0 {
			continue
		}
		// Check if any opponent can ALSO publicly support that exact open tier right now
		// and has public Association strength + workers ready to claim it on their next turn!
		contested := false
		for oi := range root.Players {
			if oi == who {
				continue
			}
			opp := &root.Players[oi]
			if opp.Available < game.WorkerCost(opp, "project") {
				continue
			}
			aPow, _ := oppActionPowerPublic(opp, "association")
			if aPow+opp.X < 5 {
				continue
			}
			if _, err := root.CheckSupport(oi, proj.ID, myOpenTier, ""); err == nil {
				contested = true
				break
			}
		}
		if !contested {
			continue
		}
		// Did leaf claim myOpenTier for who?
		claimedByMe := false
		for _, lp := range leaf.Projects {
			if lp.ID == proj.ID && myOpenTier < len(lp.Occupied) && lp.Occupied[myOpenTier] == who {
				claimedByMe = true
				break
			}
		}
		if claimedByMe {
			delta += 1.15
		} else {
			delta -= 0.55
		}
	}

	// (b) Contested high-value public Display card denial (strictly known visible Display cards).
	if known != nil {
		for sl, id := range root.Display {
			if id == "" || !known[id] {
				continue
			}
			// Check whether our move removed this exact card from Display (snap or display play).
			stillInDisplay := false
			for _, lid := range leaf.Display {
				if lid == id {
					stillInDisplay = true
					break
				}
			}
			if stillInDisplay {
				continue
			}
			// Check if any opponent could publicly reach this slot next turn.
			oppReach := false
			for oi := range root.Players {
				if oi == who {
					continue
				}
				opp := &root.Players[oi]
				if sl >= game.ReputationRange(opp.Reputation) {
					continue
				}
				cPow, _ := oppActionPowerPublic(opp, "cards")
				aPow, aUp := oppActionPowerPublic(opp, "animals")
				if cPow+opp.X >= 3 || (aUp && aPow+opp.X >= 2) {
					oppReach = true
					break
				}
			}
			if !oppReach {
				continue
			}
			if d, err := game.RulesDefinition(root.Ruleset, id); err == nil {
				contestVal := 0.0
				switch d.Kind {
				case "project":
					contestVal = 0.55
				case "animal":
					if d.Animal.Appeal >= 6 || d.Animal.Conservation >= 1 {
						contestVal = 0.40
					}
				case "sponsor":
					if d.Sponsor.Level >= 4 {
						contestVal = 0.35
					}
				}
				if nPlayers >= 3 {
					contestVal *= 1.2
				}
				delta += contestVal
			}
		}
	}

	// (c) Public Break-trigger threat & excess-hand defense / denial.
	maxOppPush := 0
	oppExcessAtRoot := 0
	bestOppGap := 200
	for oi := range root.Players {
		if oi == who {
			continue
		}
		opp := &root.Players[oi]
		if push := oppMaxBreakPushPublic(opp); push > maxOppPush {
			maxOppPush = push
		}
		hLimOpp := game.HandLimit(opp)
		if len(opp.Hand) > hLimOpp {
			oppExcessAtRoot += len(opp.Hand) - hLimOpp
		}
		oppGap := game.ConservationThreshold(opp.Conservation) - opp.Appeal
		if oppGap < bestOppGap {
			bestOppGap = oppGap
		}
	}

	meRoot := &root.Players[who]
	meLeaf := &leaf.Players[who]
	myLimRoot := game.HandLimit(meRoot)
	myLimLeaf := game.HandLimit(meLeaf)
	if leaf.Round > root.Round {
		// Our action triggered a Break: reward forcing opponent excess discards when we don't suffer more.
		myExcess := max(0, len(meRoot.Hand)-myLimRoot)
		if oppExcessAtRoot > myExcess {
			delta += clampF(0.30*float64(oppExcessAtRoot-myExcess), 0, 0.90)
		}
	} else {
		remBreak := max(0, leaf.BreakLimit-leaf.Break)
		if remBreak <= maxOppPush && len(meLeaf.Hand) > myLimLeaf && len(meLeaf.Hand) > len(meRoot.Hand) {
			// Drawing/keeping above hand limit right before an opponent can trigger Break!
			excess := len(meLeaf.Hand) - myLimLeaf
			delta -= clampF(0.30*float64(excess), 0, 0.90)
		}
	}

	// (d) Public opponent endgame crossing clock (oppGap <= 12, !leaf.FinalTriggered).
	if bestOppGap <= 12 && !leaf.FinalTriggered {
		dVP := game.BGAScore(meLeaf.Appeal, meLeaf.Conservation) - game.BGAScore(meRoot.Appeal, meRoot.Conservation)
		if dVP <= 0 {
			urg := clampF(float64(13-bestOppGap)/8.0, 0.35, 1.0)
			if cmd.Mode == "x" || (cmd.Action == "cards" && cmd.Mode == "draw") {
				delta -= 0.95 * urg
			} else if cmd.Action == "build" && len(meLeaf.Enclosures) > len(meRoot.Enclosures) {
				// Empty setup build with 0 immediate VP when opponent may cross next turn.
				delta -= 0.55 * urg
			}
		}
	}

	return clampF(delta, -2.5, 2.5)
}

// endgameRaceAdjustment evaluates the "cross now vs wait 1 turn" trade-off when
// MinGapToEnd <= 16 and !root.FinalTriggered, strictly using own known ProjectedFinalScore
// and PUBLIC opponent state (zero hidden objective/hand leakage). Bounded in [-3.6, +2.4] VP.
func endgameRaceAdjustment(root, leaf *game.State, who int, known map[string]bool) float64 {
	if root == nil || leaf == nil || root.FinalTriggered || len(root.Players) <= 1 {
		return 0
	}
	if leaf.Phase == "ended" || leaf.Phase == "exerciseComplete" || !leaf.FinalTriggered {
		return 0
	}
	ownProj := game.ProjectedFinalScore(leaf, who, known)
	bestOppProjected := math.Inf(-1)
	for oi := range leaf.Players {
		if oi == who {
			continue
		}
		opp := &leaf.Players[oi]
		oppPub := float64(game.BGAScore(opp.Appeal, opp.Conservation))
		// Public played endgame sponsors ONLY (zero private objectives!).
		for _, id := range opp.Played {
			d, err := game.RulesDefinition(leaf.Ruleset, id)
			if err != nil || d.Kind != "sponsor" {
				continue
			}
			if res, err := leaf.EvaluateSponsor(oi, id); err == nil {
				oppPub += float64(res.Appeal) + float64(res.Conservation)*2.6
			}
		}
		// Neutral public baseline for opponent's hidden endgame objective (~4 CP = 8 VP)
		// plus estimated 1-turn final scoring burst from public money/workers.
		estFinalTurn := 8.5 + clampF(float64(opp.Money)/10.0, 0, 4.0) + float64(min(opp.Available, 2))*1.25
		oppTotal := oppPub + 8.0 + estFinalTurn
		if oppTotal > bestOppProjected {
			bestOppProjected = oppTotal
		}
	}
	marginAfterOpp := ownProj - bestOppProjected
	if marginAfterOpp >= 4.0 {
		// Crossing now locks in a comfortable lead and denies opponent extra turns!
		return clampF(0.60+0.12*marginAfterOpp, 0, 2.4)
	}
	if marginAfterOpp < -2.0 {
		// Crossing now hands opponent a winning final turn (Q018 defense!).
		return -clampF(0.80+0.18*(-marginAfterOpp), 0, 3.6)
	}
	return 0
}
