package game

// State is private server state. Only View may cross a player connection.
type State struct {
	InitialReputation int `json:"initialReputation,omitempty"`
	// Replay-only compatibility context. New games use the corrected map11 cap.
	LegacyMap11UpgradeCap bool                `json:"legacyMap11UpgradeCap,omitempty"`
	ActionDraft           *ActionDraft        `json:"actionDraft,omitempty"`
	VenomRemovedOwn       bool                `json:"venomRemovedOwn,omitempty"`
	VenomSettled          bool                `json:"venomSettled,omitempty"`
	ConfirmationEnabled   bool                `json:"confirmationEnabled,omitempty"`
	AwaitingConfirmation  bool                `json:"awaitingConfirmation,omitempty"`
	InformationVersion    int                 `json:"informationVersion,omitempty"`
	BonusTiles            map[string][]string `json:"bonusTiles"`
	DisplayMarks          map[string]int      `json:"displayMarks,omitempty"`
	UnusedProjects        []string            `json:"unusedProjects"`
	ResolutionStack       []*Resolution       `json:"resolutionStack,omitempty"`
	Options               GameOptions         `json:"options"`
	Exercise              string              `json:"exercise,omitempty"`
	Ruleset               string              `json:"ruleset"`
	ObjectiveDeck         []string            `json:"objectiveDeck"`
	ObjectiveDiscard      []string            `json:"objectiveDiscard"`
	ScoreDetails          []FinalResult       `json:"scoreDetails,omitempty"`
	Resolution            *Resolution         `json:"resolution,omitempty"`
	Version               int                 `json:"version"`
	Seed                  uint64              `json:"seed"`
	Turn                  int                 `json:"turn"`
	Active                int                 `json:"active"`
	Phase                 string              `json:"phase"`
	Players               []Player            `json:"players"`
	Deck                  []string            `json:"deck"`
	Discard               []string            `json:"discard"`
	Display               []string            `json:"display"`
	Break                 int                 `json:"break"`
	BreakLimit            int                 `json:"breakLimit"`
	Round                 int                 `json:"round"`
	FinalLeft             int                 `json:"finalLeft"`
	FinalTriggered        bool                `json:"finalTriggered"`
	FinalTriggerTurn      int                 `json:"finalTriggerTurn"`
	ObjectivesChosen      bool                `json:"objectivesChosen"`
	InBreak               bool                `json:"inBreak"`
	Projects              []Project           `json:"projects"`
	Donations             []int               `json:"donations"`
	Messages              []string            `json:"messages"`
	Pending               []Choice            `json:"pending"`
	Revealed              []string            `json:"revealed"`
}
type Player struct {
	TurnsTaken           int                 `json:"turnsTaken,omitempty"`
	BuiltSpecialFamilies map[string]bool     `json:"builtSpecialFamilies,omitempty"`
	Camouflages          []string            `json:"camouflages,omitempty"`
	ClaimedContinents    []string            `json:"claimedContinents,omitempty"`
	Rescued              []string            `json:"rescued,omitempty"`
	SponsorChoices       map[string]string   `json:"sponsorChoices,omitempty"`
	CardTokens           map[string]int      `json:"cardTokens,omitempty"`
	BonusTiles           []string            `json:"bonusTiles,omitempty"`
	UsedBonusTiles       []string            `json:"usedBonusTiles,omitempty"`
	ConservationClaims   []int               `json:"conservationClaims,omitempty"`
	Multipliers          map[string]int      `json:"multipliers,omitempty"`
	DevelopmentClaims    []int               `json:"developmentClaims,omitempty"`
	AssociationWorkers   map[string]int      `json:"associationWorkers,omitempty"`
	Stored               []string            `json:"stored,omitempty"`
	DiscardBoostUnlocked bool                `json:"discardBoostUnlocked,omitempty"`
	DiscardBoostUsed     bool                `json:"discardBoostUsed,omitempty"`
	Tucked               map[string][]string `json:"tucked,omitempty"`
	HarborUsed           bool                `json:"harborUsed,omitempty"`
	Pouch                []string            `json:"pouch,omitempty"`
	MapID                string              `json:"mapId,omitempty"`
	Supports             []ProjectSupport    `json:"supports,omitempty"`
	ID                   int                 `json:"id"`
	Name                 string              `json:"name"`
	Money                int                 `json:"money"`
	Appeal               int                 `json:"appeal"`
	Conservation         int                 `json:"conservation"`
	Reputation           int                 `json:"reputation"`
	X                    int                 `json:"x"`
	Workers              int                 `json:"workers"`
	Available            int                 `json:"available"`
	Used                 map[string]int      `json:"used"`
	Actions              []ActionCard        `json:"actions"`
	Hand                 []string            `json:"hand"`
	Played               []string            `json:"played"`
	Enclosures           []Enclosure         `json:"enclosures"`
	Partners             []string            `json:"partners"`
	Universities         []string            `json:"universities"`
	Claimed              []string            `json:"claimed"`
	Bonuses              []string            `json:"bonuses"`
	Income               int                 `json:"income"`
	Discount             int                 `json:"discount"`
	Score                int                 `json:"score"`
	Objectives           []string            `json:"objectives"`
}
type ActionCard struct {
	Venom       bool   `json:"venom,omitempty"`
	Constricted bool   `json:"constricted,omitempty"`
	Kind        string `json:"kind"`
	Upgraded    bool   `json:"upgraded"`
	Variant     int    `json:"variant,omitempty"`
}
type Hex struct {
	Q int `json:"q"`
	R int `json:"r"`
}
type Cell struct {
	Hex
	Area       string `json:"area,omitempty"`
	Terrain    string `json:"terrain"`
	Bonus      string `json:"bonus,omitempty"`
	Restricted bool   `json:"restricted,omitempty"`
}
type Enclosure struct {
	Spaces map[string]int `json:"spaces,omitempty"`
	ID     int            `json:"id"`
	Cells  []Hex          `json:"cells"`
	Animal string         `json:"animal,omitempty"`
	Kind   string         `json:"kind"`
}
type Choice struct {
	Player int    `json:"player"`
	Kind   string `json:"kind"`
	Count  int    `json:"count"`
	Reason string `json:"reason"`
}
type Requirement struct {
	Kind  string `json:"kind"`
	Tag   string `json:"tag,omitempty"`
	Value int    `json:"value"`
}
type Effect struct {
	Trigger string `json:"trigger"`
	Op      string `json:"op"`
	Value   int    `json:"value"`
	Tag     string `json:"tag,omitempty"`
}
type Teaching struct {
	Timing        string   `json:"timing"`
	Prerequisites string   `json:"prerequisites"`
	Steps         []string `json:"steps"`
	Ongoing       string   `json:"ongoing"`
	Pitfalls      []string `json:"pitfalls"`
	Source        string   `json:"source"`
}
type Card struct {
	EngineReady  bool          `json:"engineReady"`
	ID           string        `json:"id"`
	Name         string        `json:"name"`
	Kind         string        `json:"kind"`
	Cost         int           `json:"cost"`
	Size         int           `json:"size"`
	Level        int           `json:"level"`
	Tags         []string      `json:"tags"`
	Requirements []Requirement `json:"requirements"`
	Effects      []Effect      `json:"effects"`
	Teaching     Teaching      `json:"teaching"`
	Provenance   string        `json:"provenance"`
	Icon         string        `json:"icon"`
}
type Project struct {
	Row        string `json:"row"`
	ID         string `json:"id"`
	Name       string `json:"name"`
	Tag        string `json:"tag"`
	Thresholds []int  `json:"thresholds"`
	Rewards    []int  `json:"rewards"`
	Occupied   []int  `json:"occupied"`
}
type Task struct {
	ExtraWorkers int    `json:"extraWorkers,omitempty"`
	Kind         string `json:"kind"`
	Target       string `json:"target"`
	Tier         int    `json:"tier"`
	Animal       string `json:"animal,omitempty"`
}

// Command is an atomic intent. The reducer validates it against the current state.
type Command struct {
	Relocations             []Relocation `json:"relocations,omitempty"`
	SponsorDiscount         bool         `json:"sponsorDiscount,omitempty"`
	ConfirmTurn             bool         `json:"confirmTurn,omitempty"`
	AnimalWaiver            bool         `json:"animalWaiver,omitempty"`
	AnimalExtraPayment      bool         `json:"animalExtraPayment,omitempty"`
	AnimalWaiverRequirement string       `json:"animalWaiverRequirement,omitempty"`
	Camouflage              string       `json:"camouflage,omitempty"`
	IgnoreRequirement       string       `json:"ignoreRequirement,omitempty"`
	SpendCardTokens         []string     `json:"spendCardTokens,omitempty"`
	UseBonus                string       `json:"useBonus,omitempty"`
	DiscardBoost            string       `json:"discardBoost,omitempty"`
	SourceAllocation        map[int]int  `json:"sourceAllocation,omitempty"`
	Allocation              map[int]int  `json:"allocation,omitempty"`
	Kind                    string       `json:"kind"`
	Player                  int          `json:"player"`
	Action                  string       `json:"action"`
	Boost                   int          `json:"boost"`
	Mode                    string       `json:"mode"`
	Cards                   []string     `json:"cards"`
	Discard                 []string     `json:"discard"`
	Slots                   []int        `json:"slots"`
	Cells                   []Hex        `json:"cells"`
	Buildings               []Building   `json:"buildings"`
	Enclosures              []int        `json:"enclosures"`
	Tasks                   []Task       `json:"tasks"`
	Donate                  bool         `json:"donate"`
	Target                  string       `json:"target"`
	Choice                  string       `json:"choice"`
}
type Building struct {
	Kind  string `json:"kind"`
	Cells []Hex  `json:"cells"`
}
type Event struct {
	UndoTo        *int    `json:"undoTo,omitempty"`
	ObjectiveOnly bool    `json:"objectiveOnly,omitempty"`
	Seq           int     `json:"seq"`
	Command       Command `json:"command"`
}

// JournalEntry contains only public settlement text, never a command payload.
// Seq identifies the intent that produced the message, including abandoned branches.
type JournalEntry struct {
	ID       string `json:"id"`
	Seq      int    `json:"seq"`
	Message  string `json:"message"`
	Undone   bool   `json:"undone"`
	UndoneAt int    `json:"undoneAt,omitempty"`
}
type PlayerView struct {
	HarborAvailable      bool           `json:"harborAvailable,omitempty"`
	SponsorLevelDiscount int            `json:"sponsorLevelDiscount,omitempty"`
	DonationCost         int            `json:"donationCost"`
	Icons                map[string]int `json:"icons"`
	Player
	HandCount       int   `json:"handCount"`
	StoredCount     int   `json:"storedCount"`
	ActionStrengths []int `json:"actionStrengths"`
}
type AssociationTileSupply struct {
	Board   bool `json:"board"`
	Reserve int  `json:"reserve"`
}
type View struct {
	InitialReputation         int                              `json:"initialReputation,omitempty"`
	AvailableBuilds           *[]BuildOption                   `json:"availableBuilds,omitempty"`
	CardPlayability           map[string]CardPlayability       `json:"cardPlayability,omitempty"`
	CardConditions            map[string]CardPlayability       `json:"cardConditions,omitempty"`
	CardValues                map[string]CardLiveValues        `json:"cardValues,omitempty"`
	ActionDraft               *ActionDraftView                 `json:"actionDraft,omitempty"`
	InBreak                   bool                             `json:"inBreak,omitempty"`
	AwaitingConfirmation      bool                             `json:"awaitingConfirmation,omitempty"`
	AssociationSupplies       map[string]AssociationTileSupply `json:"associationSupplies"`
	PartnerOptions            []string                         `json:"partnerOptions"`
	UniversityOptions         []string                         `json:"universityOptions"`
	AssociationProjectOptions map[string][]int                 `json:"associationProjectOptions"`
	BonusTiles                map[string][]string              `json:"bonusTiles"`
	DisplayMarks              map[string]int                   `json:"displayMarks,omitempty"`
	Options                   GameOptions                      `json:"options"`
	Exercise                  string                           `json:"exercise,omitempty"`
	Board                     []Cell                           `json:"board,omitempty"`
	Ruleset                   string                           `json:"ruleset"`
	ScoreDetails              []FinalResult                    `json:"scoreDetails,omitempty"`
	Resolution                *Resolution                      `json:"resolution,omitempty"`
	Version                   int                              `json:"version"`
	Turn                      int                              `json:"turn"`
	Active                    int                              `json:"active"`
	Phase                     string                           `json:"phase"`
	Players                   []PlayerView                     `json:"players"`
	Display                   []string                         `json:"display"`
	DeckCount                 int                              `json:"deckCount"`
	DiscardCount              int                              `json:"discardCount"`
	Break                     int                              `json:"break"`
	BreakLimit                int                              `json:"breakLimit"`
	Round                     int                              `json:"round"`
	FinalLeft                 int                              `json:"finalLeft"`
	FinalTriggered            bool                             `json:"finalTriggered"`
	Projects                  []Project                        `json:"projects"`
	Donations                 []int                            `json:"donations"`
	Messages                  []string                         `json:"messages"`
	Pending                   []Choice                         `json:"pending"`
	Revealed                  []string                         `json:"revealed"`
	You                       int                              `json:"you"`
}
