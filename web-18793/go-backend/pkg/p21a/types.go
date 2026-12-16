package p21a

import "time"

type MapInfo struct {
	ID                    string  `json:"id"`
	Name                  string  `json:"name"`
	OpennessIndex         float64 `json:"opennessIndex"`
	WaterRockRatio        float64 `json:"waterRockRatio"`
	PlacementBonusDensity float64 `json:"placementBonusDensity"`
}

type PlayerStats struct {
	OwnTurns                 int     `json:"ownTurns"`
	DrawTurns                int     `json:"drawTurns"`
	MoneyTurns               int     `json:"moneyTurns"`
	AnimalTurns              int     `json:"animalTurns"`
	ConservTurns             int     `json:"conservTurns"`
	Upgrades                 int     `json:"upgrades"`
	Donations                int     `json:"donations"`
	LethalCloserExecutions   int     `json:"lethalCloserExecutions"`
	SafeLethalExecutions     int     `json:"safeLethalExecutions"`
	FastRolloutTriggers      int     `json:"fastRolloutTriggers"`
	FastRolloutPasses        int     `json:"fastRolloutPasses"`
	FastRolloutLatencySumMs  float64 `json:"fastRolloutLatencySumMs"`
	StallRescueTriggers      int     `json:"stallRescueTriggers"`
	OverrideCount            int     `json:"overrideCount"`
	FirstPartnerZooOrUnivTurn int    `json:"firstPartnerZooOrUnivTurn"`
	First2CPTurn             int     `json:"first2CPTurn"`
	FirstUpgradeTurn         int     `json:"firstUpgradeTurn"`
	SecondUpgradeTurn        int     `json:"secondUpgradeTurn"`
	ThirdUpgradeTurn         int     `json:"thirdUpgradeTurn"`
	UpgradesByTurn15         int     `json:"upgradesByTurn15"`
	UpgradesByTurn20         int     `json:"upgradesByTurn20"`
	MultiTasks               int     `json:"multiTasks"`
	MultiBuilds              int     `json:"multiBuilds"`
	DualAnimals              int     `json:"dualAnimals"`
	MegaburstExecutions      int     `json:"megaburstExecutions"`
	OpeningSolverOverrides   int     `json:"openingSolverOverrides"`
	DirectDisplayPlays       int     `json:"directDisplayPlays"`
	EfficientSponsorsPlayed  int     `json:"efficientSponsorsPlayed"`
	EndingConservation       int     `json:"endingConservation"`
	EndingAppeal             int     `json:"endingAppeal"`
	DecisionCount            int     `json:"decisionCount"`
	DecisionLatencyTotalMs   float64 `json:"decisionLatencyTotalMs"`
}

type LeadingOpponentInfo struct {
	MinOppTrackGap       int
	MaxOppProjectedScore int
	LeaderPlayerID       int
}

type MatchJob struct {
	Track        string `json:"track"`
	MatchID      int    `json:"matchId"`
	ClusterID    int    `json:"clusterId"`
	SourceGroup  string `json:"sourceGroup"`
	OrigClID     int    `json:"origClId"`
	Seed         uint64 `json:"seed"`
	MapID        string `json:"mapId"`
	Ruleset      string `json:"ruleset"`
	ActionCards  string `json:"actionCards"`
	PlayerCount  int    `json:"playerCount"`
	Seat0Policy  string `json:"seat0Policy"`
	Seat1Policy  string `json:"seat1Policy"`
	Seat2Policy  string `json:"seat2Policy,omitempty"`
	Seat3Policy  string `json:"seat3Policy,omitempty"`
}

type MatchOutcome struct {
	Track            string       `json:"track"`
	MatchID          int          `json:"matchId"`
	ClusterID        int          `json:"clusterId"`
	SourceGroup      string       `json:"sourceGroup"`
	OrigClID         int          `json:"origClId"`
	Seed             uint64       `json:"seed"`
	MapID            string       `json:"mapId"`
	Ruleset          string       `json:"ruleset"`
	ActionCards      string       `json:"actionCards"`
	PlayerCount      int          `json:"playerCount"`
	Seat0Policy      string       `json:"seat0Policy"`
	Seat1Policy      string       `json:"seat1Policy"`
	Completed        bool         `json:"completed"`
	TotalSteps       int          `json:"totalSteps"`
	TotalTurns       int          `json:"totalTurns"`
	WinnerSeat       int          `json:"winnerSeat"`
	WinnerTurns      int          `json:"winnerTurns"`
	ScoreMargin      int          `json:"scoreMargin"`
	PolicyWon        bool         `json:"policyWon"`
	Tied             bool         `json:"tied"`
	PolicyHalfWin    float64      `json:"policyHalfWin"`
	PolicyRank       int          `json:"policyRank"`
	PolicyWon1st     bool         `json:"policyWon1st"`
	PolicyTop2       bool         `json:"policyTop2"`
	MarginOverSecond int          `json:"marginOverSecond"`
	DurationMs       int64        `json:"durationMs"`
	AvgStepLatencyMs float64      `json:"avgStepLatencyMs"`
	Seat0Score       int          `json:"seat0Score"`
	Seat1Score       int          `json:"seat1Score"`
	Seat0Stats       PlayerStats  `json:"seat0Stats"`
	Seat1Stats       PlayerStats  `json:"seat1Stats"`
}

type ExecutionTimer struct {
	Start time.Time
}

func NewTimer() ExecutionTimer {
	return ExecutionTimer{Start: time.Now()}
}

func (t ExecutionTimer) ElapsedMs() float64 {
	return float64(time.Since(t.Start).Nanoseconds()) / 1e6
}
