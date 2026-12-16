package game

import "fmt"

// The execution host remains the animal which started this ability. The trail
// only prevents cycling through the same copied Symbiosis again; it is saved
// with the input so reload/replay cannot reset the chain. This source binding
// is an explicit trainer policy, not a claimed platform-specific ruling.
func (s *State) openSymbiosis(source string, trail []string) error {
	p := &s.Players[s.Resolution.Player]
	options := []string{}
	for _, id := range p.Played {
		if id == source || contains(p.Rescued, id) {
			continue
		}
		d, err := s.definition(id)
		if err != nil {
			return err
		}
		if d.Kind != "animal" || !contains(d.Animal.Tags, "sea_animal") {
			continue
		}
		for i, a := range s.animalAbilities(d) {
			if a.Type == "symbiosis" && contains(trail, id) {
				continue
			}
			options = append(options, fmt.Sprintf("%s:%d", id, i))
		}
	}
	if len(options) == 0 {
		s.log(p.Name + " 的共生没有可继续复制的普通能力，结束本次复制")
		return nil
	}
	s.input("symbiosis", source, 1, options)
	s.Resolution.Input.CopyTrail = append([]string{}, trail...)
	return nil
}
