package game

// BuildOption identifies a building definition, not a placement. Extra selects
// the marine variant's independent allowance rather than ordinary strength.
type BuildOption struct {
	Kind  string `json:"kind"`
	Size  int    `json:"size"`
	Extra bool   `json:"extra,omitempty"`
}

// A nil pointer omits the field outside this window; a present empty list means
// there is currently no legal building. No optional rewards are predicted.
func (s *State) projectAvailableBuilds(viewer int) *[]BuildOption {
	r := s.Resolution
	if viewer < 0 || viewer >= len(s.Players) || s.Phase != "playing" || s.Active != viewer || s.InBreak || s.AwaitingConfirmation || r == nil || r.Player != viewer || r.Action != "build" || r.Phase != "main" || r.Closed || r.Input != nil || len(s.Pending) == 0 || s.Pending[0].Player != viewer || s.Pending[0].Kind != "buildNext" {
		return nil
	}
	p := &s.Players[viewer]
	options := []BuildOption{}
	for size := 1; size <= 5; size++ {
		if s.hasAvailableBuildingPlacement(p, r, BuildingShape("enclosure", size), "enclosure", false) {
			options = append(options, BuildOption{Kind: "enclosure", Size: size})
		}
	}
	for _, kind := range []string{"kiosk", "pavilion", "petting_zoo", "small_aquarium", "large_aquarium", "reptile_house", "large_bird_aviary"} {
		shape := BuildingShape(kind, 0)
		if s.hasAvailableBuildingPlacement(p, r, shape, kind, false) {
			options = append(options, BuildOption{Kind: kind, Size: len(shape)})
		}
	}
	if kind, _, err := marineExtraBuildingTerms(r); err == nil {
		shape := BuildingShape(kind, 0)
		if s.hasAvailableBuildingPlacement(p, r, shape, kind, true) {
			options = append(options, BuildOption{Kind: kind, Size: len(shape), Extra: true})
		}
	}
	return &options
}

func (s *State) hasAvailableBuildingPlacement(p *Player, r *Resolution, shape []Hex, kind string, extra bool) bool {
	if len(shape) == 0 {
		return false
	}
	// Reject impossible budgets before scanning the map. Terrain surcharges are
	// still calculated for each placement by the same rule used in buildStep.
	if extra {
		_, price, err := marineExtraBuildingTerms(r)
		if err != nil || p.Money < price {
			return false
		}
	} else {
		if _, err := ordinaryBuildingAllowance(r, Building{Kind: kind, Cells: shape}); err != nil || p.Money < 2*len(shape) {
			return false
		}
	}
	for _, cell := range boardReadOnly(p) {
		for rotation := 0; rotation < 6; rotation++ {
			for _, flip := range []bool{false, true} {
				cells := Transform(shape, rotation, flip, Hex{})
				anchor := cells[0]
				for i := range cells {
					cells[i].Q += cell.Q - anchor.Q
					cells[i].R += cell.R - anchor.R
				}
				b := Building{Kind: kind, Cells: cells}
				price := 0
				var err error
				if extra {
					_, price, err = marineExtraBuildingTerms(r)
				} else {
					_, price, _, err = ordinaryBuildingTerms(p, r, b)
				}
				if err == nil && s.validatePaidBuildingWithPrice(p, b, r.Upgraded, price, !extra && r.Variant == 4) == nil {
					return true
				}
			}
		}
	}
	return false
}
