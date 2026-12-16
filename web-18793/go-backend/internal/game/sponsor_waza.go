package game

import (
	"fmt"
	"slices"
)

// 228 extends the current Animals execution. It grants no new action, action
// strength, or slide, and its market card cannot pay for the preceding play.
func (s *State) continueSmallAnimalProgram() (bool, error) {
	r := s.Resolution
	p := &s.Players[r.Player]
	if r.SmallProgramStep == "" {
		r.SmallProgramStep = "done"
		if !contains(p.Played, "228") || len(r.AnimalsPlayed) == 0 {
			return false, nil
		}
		// v27 provisional policy: acquiring 228 during this main action can
		// qualify at completion; all animals already played must still be small.
		for _, id := range r.AnimalsPlayed {
			d, err := s.definition(id)
			if err != nil {
				return false, err
			}
			if !isSizeClass(d.Animal.Size, "small") {
				return false, nil
			}
		}
		r.SmallProgramStep = "hand"
	}
	if r.SmallProgramStep == "hand" {
		s.input("wazaSmallAnimal", "228", 1, nil)
		return true, nil
	}
	if r.SmallProgramStep == "display" {
		ids := []string{}
		for _, id := range s.Display {
			if id == "" {
				continue
			}
			d, err := s.definition(id)
			if err != nil {
				return false, err
			}
			if d.Kind == "animal" && isSizeClass(d.Animal.Size, "small") {
				ids = append(ids, id)
			}
		}
		if len(ids) > 0 {
			s.input("wazaSmallDisplay", "228", 1, ids)
			return true, nil
		}
		r.SmallProgramStep = "done"
	}
	return false, nil
}

func (s *State) chooseSmallAnimalProgram(c Command, in *EffectInput) error {
	r := s.Resolution
	p := &s.Players[r.Player]
	if r.Action != "animals" || r.Phase != "main" || in.Source != "228" {
		return fmt.Errorf("不在WAZA小动物计划的结算窗口")
	}
	if in.Kind == "wazaSmallAnimal" {
		if r.SmallProgramStep != "hand" {
			return fmt.Errorf("追加动物机会已经使用")
		}
		r.SmallProgramStep = "display"
		if c.Choice == "skip" {
			return nil
		}
		if len(c.Cards) != 1 || !contains(p.Hand, c.Cards[0]) {
			return fmt.Errorf("WAZA追加动物只能来自当前手牌")
		}
		d, err := s.definition(c.Cards[0])
		if err != nil {
			return err
		}
		if d.Kind != "animal" || !isSizeClass(d.Animal.Size, "small") {
			return fmt.Errorf("只能追加牌面为1、2格或萌宠的小型动物")
		}
		r.Remaining = 1
		return s.admitAnimal(c)
	}
	if r.SmallProgramStep != "display" {
		return fmt.Errorf("公共小动物机会已经使用")
	}
	if c.Choice != "skip" {
		if len(c.Cards) != 1 || !contains(in.Cards, c.Cards[0]) {
			return fmt.Errorf("请选择当前展示区的一张小型动物")
		}
		ix := slices.Index(s.Display, c.Cards[0])
		if ix < 0 {
			return fmt.Errorf("目标已不在展示区")
		}
		id, err := s.leaveDisplay(ix, false)
		if err != nil {
			return err
		}
		p.Hand = append(p.Hand, id)
		s.log(p.Name + " 通过228领取公共小型动物 " + id + "；回合末再补列")
	}
	r.SmallProgramStep = "done"
	return nil
}

func (s *State) chooseWazaSize(p *Player, source, class string) error {
	if source != "227" || !contains([]string{"small", "large"}, class) || p.SponsorChoices[source] != "" {
		return fmt.Errorf("WAZA专项任务须且只能选择一次小型或大型")
	}
	if p.SponsorChoices == nil {
		p.SponsorChoices = map[string]string{}
	}
	p.SponsorChoices[source] = class
	// Hold misses outside both piles until the search finishes. A deck recycle
	// cannot reveal these same cards repeatedly when no matching animal exists.
	misses := []string{}
	limit := len(s.Deck) + len(s.Discard)
	for i := 0; i < limit; i++ {
		id := s.draw()
		if id == "" {
			break
		}
		if i == 0 {
			s.InformationVersion++
		}
		d, err := s.definition(id)
		if err != nil {
			return err
		}
		if d.Kind == "animal" && isSizeClass(d.Animal.Size, class) {
			p.Hand = append(p.Hand, id)
			break
		}
		misses = append(misses, id)
	}
	if s.Ruleset == "marine" {
		s.Deck = append(s.Deck, misses...)
	} else {
		s.Discard = append(s.Discard, misses...)
	}
	s.log(p.Name + " 的WAZA专项任务选择" + map[string]string{"small": "小型", "large": "大型"}[class] + "；按当前版本处理未命中牌，不触发冲浪")
	return nil
}
func wazaAnimalAllowed(p *Player, a AnimalFacts) error {
	if !contains(p.Played, "227") {
		return nil
	}
	class := p.SponsorChoices["227"]
	if !contains([]string{"small", "large"}, class) {
		return fmt.Errorf("须先完成WAZA专项任务的体型选择")
	}
	if a.Size != 3 && !isSizeClass(a.Size, class) {
		return fmt.Errorf("WAZA专项任务禁止打出所选体型的相反类别；3格动物不受限制")
	}
	return nil
}
func (s *State) queueAnimalSponsorTriggers(p *Player, d Definition) error {
	if contains(p.Played, "227") && isSizeClass(d.Animal.Size, p.SponsorChoices["227"]) {
		x, _ := s.definition("227")
		es, _ := sponsorEffects(x)
		for _, e := range es {
			if e.event().Event == "animal_played" {
				v := s.sponsorRuntime("227", e)
				if len(s.Resolution.Groups) == 0 {
					s.Resolution.Groups = append(s.Resolution.Groups, []RuntimeEffect{})
				}
				s.Resolution.Groups[0] = append(s.Resolution.Groups[0], v)
			}
		}
	}
	return nil
}
