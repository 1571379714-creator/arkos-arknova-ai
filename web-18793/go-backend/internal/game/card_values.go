package game

import "fmt"

// Live values are viewer-specific admission estimates, never rewritten facts.
// Optional choices are separate alternatives and cannot lower the base value.
type CardValueSource struct {
	Label  string `json:"label"`
	Delta  int    `json:"delta"`
	Source string `json:"source,omitempty"`
}
type LiveCardNumber struct {
	Label   string            `json:"label"`
	Unit    string            `json:"unit"`
	Printed int               `json:"printed"`
	Current int               `json:"current"`
	Sources []CardValueSource `json:"sources"`
}
type CardLiveValues struct {
	Cost     *LiveCardNumber  `json:"cost,omitempty"`
	Level    *LiveCardNumber  `json:"level,omitempty"`
	Optional []LiveCardNumber `json:"optional,omitempty"`
}

func (v *LiveCardNumber) adjust(label string, delta int, source string) {
	if delta == 0 {
		return
	}
	v.Current += delta
	v.Sources = append(v.Sources, CardValueSource{Label: label, Delta: delta, Source: source})
}
func (v *LiveCardNumber) clamp() {
	if v.Current < 0 {
		v.adjust("数值最低为0", -v.Current, "minimum_zero")
	}
}

// Admission calls this exact calculation, so display fees are added after the
// discount floor and each repeated matching continent icon retains its discount.
func (s *State) animalAdmissionValue(p *Player, d Definition, r *Resolution, from int) (LiveCardNumber, error) {
	v := LiveCardNumber{Label: "入园费用", Unit: "money", Printed: d.Animal.Cost, Current: d.Animal.Cost, Sources: []CardValueSource{}}
	v.adjust("动物折扣", -p.Discount, "discount")
	for _, modifier := range s.sponsorModifierSources(p, "discount_animal_cost") {
		if !isSizeClass(d.Animal.Size, modifier.Effect.SizeClass) {
			continue
		}
		n, err := s.sponsorNumber(p.ID, modifier.Effect.Count, nil)
		if err != nil {
			return v, err
		}
		v.adjust(modifier.Name, -n, modifier.ID)
	}
	for _, continent := range continentTags {
		n := partnerDiscount(p, []string{continent})
		matches := 0
		for _, tag := range d.Animal.Tags {
			if tag == continent {
				matches++
			}
		}
		v.adjust(trainingLabel(continent)+"合作动物园", -n*matches, "partner:"+continent)
	}
	if r != nil && r.Variant == 3 && !r.Upgraded && r.Played == 0 {
		v.adjust("动物3 I：本次首只动物", -2, "animals_3")
	}
	v.clamp()
	if from >= 0 {
		v.adjust(fmt.Sprintf("展示区第%d槽位", from+1), from+1, "display")
	}
	return v, nil
}

func sponsorAdmissionValue(p *Player, d Definition) LiveCardNumber {
	v := LiveCardNumber{Label: "赞助商等级", Unit: "level", Printed: d.Sponsor.Level, Current: d.Sponsor.Level, Sources: []CardValueSource{}}
	v.adjust("好莱坞山：H全部覆盖", -sponsorLevelDiscount(p), "hollywood_hills")
	v.clamp()
	return v
}

func (s *State) projectCardValues(viewer int, display []string) map[string]CardLiveValues {
	if viewer < 0 || viewer >= len(s.Players) {
		return nil
	}
	p := &s.Players[viewer]
	ids := append(append([]string{}, p.Hand...), display...)
	if r := s.Resolution; r != nil && r.Player == viewer && r.Input != nil {
		ids = append(ids, r.Input.Cards...)
	}
	result := map[string]CardLiveValues{}
	var r *Resolution
	if s.Resolution != nil && s.Resolution.Player == viewer {
		r = s.Resolution
	}
	for _, id := range ids {
		d, err := s.definition(id)
		if err != nil {
			continue
		}
		from := -1
		if !contains(p.Hand, id) {
			for i, card := range display {
				if card == id {
					from = i
					break
				}
			}
		}
		// Taking a display card to hand is free. Show a fee only in the
		// current upgraded action's direct-admission window and range.
		directWindow := r != nil && !r.Closed && r.Phase == "main" && r.Upgraded && r.Input == nil && r.Action == d.Kind+"s"
		if directWindow && d.Kind == "animal" {
			directWindow = r.Remaining > 0
		}
		if directWindow && d.Kind == "sponsor" {
			directWindow = r.Remaining >= effectiveSponsorLevel(p, d) && (r.SponsorWindow == "" || r.SponsorWindow == "main")
		}
		if !directWindow || from+1 > ReputationRange(p.Reputation) {
			from = -1
		}
		values := CardLiveValues{}
		switch d.Kind {
		case "animal":
			var animalR *Resolution
			if r != nil && r.Action == "animals" && r.Phase == "main" && r.Remaining > 0 && !r.Closed {
				animalR = r
			}
			v, err := s.animalAdmissionValue(p, d, animalR, from)
			if err != nil {
				continue
			} // An unknown modifier is never shown as zero.
			values.Cost = &v
		case "sponsor":
			v := sponsorAdmissionValue(p, d)
			values.Level = &v
			if from >= 0 {
				fee := LiveCardNumber{Label: "展示区出牌费用", Unit: "money", Sources: []CardValueSource{}}
				fee.adjust(fmt.Sprintf("展示区第%d槽位", from+1), from+1, "display")
				values.Cost = &fee
			}
		default:
			continue
		}
		result[id] = values
	}
	return result
}
