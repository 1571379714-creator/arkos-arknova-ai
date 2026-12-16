package game

// Base components contain four tiles of every continent and four of every
// ordinary university. The tile currently on the association board is not in
// the reserve from which Marine Association 1 acquires its tiles.
func (s *State) developmentTileCount(kind, target string) int {
	n := 0
	for _, p := range s.Players {
		items := p.Partners
		if kind == "university" {
			items = p.Universities
		}
		for _, item := range items {
			if item == target {
				n++
			}
		}
	}
	return n
}

func (s *State) developmentBoardAvailable(kind, target string) bool {
	if s.developmentTileCount(kind, target) >= 4 {
		return false
	}
	for _, p := range s.Players {
		if p.Used[kind+":"+target] > 0 {
			return false
		}
	}
	return true
}

func (s *State) developmentSupplyRemaining(kind, target string) int {
	n := 4 - s.developmentTileCount(kind, target)
	if s.developmentBoardAvailable(kind, target) {
		n--
	}
	return max(0, n)
}

// Called only for an association task or its task picker. Free development
// rewards call the ordinary acquisition functions and do not inherit this.
func (s *State) associationUsesSupply(p *Player, kind string) bool {
	if s.Ruleset != "marine" {
		return false
	}
	variant, up := s.effectiveActionVariant(p, "association"), false
	_, up = s.effectiveAction(p, "association")
	if r := s.Resolution; r != nil && r.Player == p.ID && r.Action == "association" && r.Phase == "main" {
		variant, up = r.Variant, r.Upgraded
	}
	return variant == 1 && (kind == "partner" || kind == "university" && up)
}

func partnerDiscount(p *Player, tags []string) int {
	n := 0
	for _, tag := range tags {
		for _, partner := range p.Partners {
			if partner == tag {
				n += 3
			}
		}
	}
	return n
}

func (s *State) associationPartnerOptions(p *Player) []string {
	_, up := s.effectiveAction(p, "association")
	if r := s.Resolution; r != nil && r.Player == p.ID && r.Action == "association" {
		up = r.Upgraded
	}
	options := []string{}
	for _, id := range continentTags {
		if s.partnerAvailable(p, id, up, s.associationUsesSupply(p, "partner")) == nil {
			options = append(options, id)
		}
	}
	return options
}
