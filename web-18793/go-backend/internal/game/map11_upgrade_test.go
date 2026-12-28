package game

import "testing"

func fourUpgradedMap11(t *testing.T) *State {
	s := mapped(t, "11")
	for i := range s.Players[0].Actions {
		s.Players[0].Actions[i].Upgraded = s.Players[0].Actions[i].Kind != "sponsors"
	}
	return s
}

func TestMap11FifthUpgradeFromWorkerAndReputation(t *testing.T) {
	for _, source := range []string{"worker", "reputation", "development"} {
		t.Run(source, func(t *testing.T) {
			s := fourUpgradedMap11(t)
			p := &s.Players[0]
			money, x, hand := p.Money, p.X, len(p.Hand)
			switch source {
			case "worker":
				p.Workers = 2
				p.Available = 1
				if err := s.hireWorkers(p, 1); err != nil {
					t.Fatal(err)
				}
			case "reputation":
				p.Reputation = 4
				if err := s.gainReputation(p, 2); err != nil {
					t.Fatal(err)
				}
			case "development":
				if err := s.developmentEffects(p, []MapEffect{{Op: "upgrade_action_card", Count: 1}}); err != nil {
					t.Fatal(err)
				}
			}
			if len(s.Pending) == 0 || s.Pending[0].Kind != "upgrade" {
				t.Fatal("fifth upgrade reward lost", s.Pending)
			}
			s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "upgrade", Target: "sponsors"})
			count := 0
			for _, a := range s.Players[0].Actions {
				if a.Upgraded {
					count++
				}
			}
			if count != 5 {
				t.Fatal("fifth card not upgraded", count)
			}
			if s.Players[0].Money != money || s.Players[0].X != x || len(s.Players[0].Hand) != hand {
				t.Fatal("upgrade consumed unrelated resources")
			}
			if source == "reputation" && s.Players[0].Reputation != 6 {
				t.Fatal("reputation continuation lost", s.Players[0].Reputation)
			}
		})
	}
	t.Log("contentHash", ContentHash())
}

func TestMap11NoSixthUpgradeOrDuplicateWorkerReward(t *testing.T) {
	s := fourUpgradedMap11(t)
	p := &s.Players[0]
	p.Workers = 2
	if err := s.hireWorkers(p, 1); err != nil {
		t.Fatal(err)
	}
	s = applyOK(t, s, Command{Kind: "choice", Choice: "upgrade", Target: "sponsors"})
	p = &s.Players[0]
	s.Pending = nil
	s.offerUpgrade(p, "already five")
	if len(s.Pending) != 0 {
		t.Fatal("sixth upgrade offered")
	}
	if err := s.hireWorkers(p, 1); err != nil {
		t.Fatal(err)
	}
	for _, c := range s.Pending {
		if c.Kind == "upgrade" {
			t.Fatal("third-worker upgrade duplicated on fourth worker")
		}
	}
	s.Pending = []Choice{{Player: 0, Kind: "upgrade"}, {Player: 0, Kind: "reputationContinue", Count: 1}}
	p.Reputation = 5
	if err := s.settleTrackContinuations(); err != nil {
		t.Fatal(err)
	}
	if p.Reputation != 6 || len(s.Pending) != 0 {
		t.Fatal("saturated reward blocked continuation")
	}
}

func TestOtherMapsKeepFourUpgradeLimitAndLegacyReplay(t *testing.T) {
	for _, mapID := range []string{"0", "A", "12", "14", "11"} {
		s := fourUpgradedMap11(t)
		p := &s.Players[0]
		p.MapID = mapID
		s.LegacyMap11UpgradeCap = mapID == "11"
		s.offerUpgrade(p, "fixture")
		if len(s.Pending) != 0 {
			t.Fatal("unexpected fifth reward", mapID)
		}
		s.Pending = []Choice{{Player: 0, Kind: "upgrade"}}
		rejectUnchanged(t, s, Command{Kind: "choice", Choice: "upgrade", Target: "sponsors"})
	}
}
