package game

import (
	"fmt"
	"strconv"
	"strings"
)

// ActionDraft is private persistent setup state, never embedded in View.
// Publisher Marine rules pp.7-8: two passes left, then two distinct categories.
type ActionDraft struct {
	Round     int        `json:"round"`
	Packets   [][]string `json:"packets"`
	Kept      [][]string `json:"kept"`
	Required  [][]string `json:"required"`
	Submitted []bool     `json:"submitted"`
	Pool      []string   `json:"pool"`
	Final     [][]string `json:"final"`
}

type ActionDraftView struct {
	Stage     string   `json:"stage"`
	Round     int      `json:"round"`
	Packet    []string `json:"packet"`
	Kept      []string `json:"kept"`
	Required  []string `json:"required"`
	Submitted []bool   `json:"submitted"`
}

func actionDraftCard(id string) (ActionCard, bool) {
	kind, variantText, ok := strings.Cut(id, "_")
	variant, err := strconv.Atoi(variantText)
	if !ok || err != nil || !contains(ActionKinds, kind) || variant < 1 || variant > 4 {
		return ActionCard{}, false
	}
	return ActionCard{Kind: kind, Variant: variant}, true
}

func (s *State) beginActionDraft() {
	n := len(s.Players)
	d := &ActionDraft{Round: 1, Packets: make([][]string, n), Kept: make([][]string, n), Required: make([][]string, n), Submitted: make([]bool, n), Final: make([][]string, n)}
	for _, kind := range ActionKinds {
		for variant := 1; variant <= 4; variant++ {
			d.Pool = append(d.Pool, fmt.Sprintf("%s_%d", kind, variant))
		}
	}
	s.shuffle(d.Pool)
	for i := range s.Players {
		d.Packets[i] = append([]string{}, d.Pool[:3]...)
		d.Pool = d.Pool[3:]
	}
	s.ActionDraft = d
	s.Phase = "actionDraft"
	s.actionDraftPending()
	s.log("海洋行动卡轮抽：每人留1张后向左传牌；最终保留两种不同类别。")
}

func (s *State) projectActionDraft(viewer int) *ActionDraftView {
	d := s.ActionDraft
	if d == nil {
		return nil
	}
	stage := "pick"
	if d.Round == 3 {
		stage = "final"
	}
	v := &ActionDraftView{Stage: stage, Round: d.Round, Packet: []string{}, Kept: []string{}, Required: []string{}, Submitted: append([]bool{}, d.Submitted...)}
	if viewer >= 0 && viewer < len(s.Players) {
		v.Packet = append(v.Packet, d.Packets[viewer]...)
		v.Kept = append(v.Kept, d.Kept[viewer]...)
		v.Required = append(v.Required, d.Required[viewer]...)
	}
	return v
}

func (s *State) actionDraftPending() {
	s.Pending = nil
	kind, count, reason := "actionDraftPick", 1, "保留1张海洋行动卡；其他玩家提交后向左传剩余牌"
	if s.ActionDraft.Round == 3 {
		kind, count, reason = "actionDraftFinal", 2, "保留两种不同类别的行动卡；补抽的新卡必须保留"
	}
	for i, done := range s.ActionDraft.Submitted {
		if !done {
			s.Pending = append(s.Pending, Choice{i, kind, count, reason})
		}
	}
}

func (s *State) chooseActionDraft(c Command) error {
	d := s.ActionDraft
	if d == nil || c.Player < 0 || c.Player >= len(s.Players) || d.Submitted[c.Player] {
		return fmt.Errorf("当前席位没有可提交的行动卡轮抽选择")
	}
	want := 1
	available := d.Packets[c.Player]
	if d.Round == 3 {
		want = 2
		available = d.Kept[c.Player]
	}
	if len(c.Cards) != want {
		return fmt.Errorf("本轮须选择%d张行动卡", want)
	}
	seen := map[string]bool{}
	chosen := []ActionCard{}
	for _, id := range c.Cards {
		card, ok := actionDraftCard(id)
		if !ok || !contains(available, id) || seen[id] {
			return fmt.Errorf("只能选择本人当前候选中的不同实体行动卡")
		}
		seen[id] = true
		chosen = append(chosen, card)
	}
	if d.Round == 3 {
		if chosen[0].Kind == chosen[1].Kind {
			return fmt.Errorf("最终须保留两种不同的行动类别")
		}
		for _, id := range d.Required[c.Player] {
			if !seen[id] {
				return fmt.Errorf("三张同类补抽的新卡必须保留")
			}
		}
		d.Final[c.Player] = append([]string{}, c.Cards...)
	} else {
		d.Kept[c.Player] = append(d.Kept[c.Player], c.Cards[0])
		d.Packets[c.Player] = remove(d.Packets[c.Player], c.Cards[0])
	}
	d.Submitted[c.Player] = true
	// Local UI policy: lock submitted picks and pass only after every seat
	// submits. Selection identities are never included in public log messages.
	s.actionDraftPending()
	if len(s.Pending) > 0 {
		return nil
	}
	if d.Round == 3 {
		return s.finishActionDraft()
	}
	next := make([][]string, len(s.Players))
	for i, packet := range d.Packets {
		next[(i+1)%len(next)] = append([]string{}, packet...)
	}
	d.Packets = next
	d.Round++
	d.Submitted = make([]bool, len(s.Players))
	s.InformationVersion++
	if d.Round == 3 {
		for i, packet := range d.Packets {
			d.Kept[i] = append(d.Kept[i], packet...)
			d.Packets[i] = nil
		}
		// The publisher does not specify several simultaneous fallback draws.
		// Trainer policy: process seat order, drawing from the shared undealt
		// physical pool without replacement; never recycle discarded candidates.
		for i, cards := range d.Kept {
			first, _ := actionDraftCard(cards[0])
			same := true
			for _, id := range cards[1:] {
				card, _ := actionDraftCard(id)
				same = same && card.Kind == first.Kind
			}
			if !same {
				continue
			}
			eligible := []string{}
			for _, id := range d.Pool {
				card, _ := actionDraftCard(id)
				if card.Kind != first.Kind {
					eligible = append(eligible, id)
				}
			}
			if len(eligible) == 0 {
				return fmt.Errorf("轮抽补抽池没有其他行动类别")
			}
			id := eligible[s.random(len(eligible))]
			d.Pool = remove(d.Pool, id)
			d.Kept[i] = append(d.Kept[i], id)
			d.Required[i] = []string{id}
		}
	}
	s.actionDraftPending()
	return nil
}

func (s *State) finishActionDraft() error {
	d := s.ActionDraft
	s.Phase = "setup"
	s.Pending = nil
	for i := range s.Players {
		p := &s.Players[i]
		p.Objectives = s.drawObjectives(2)
		order := append([]string{}, ActionKinds[1:]...)
		s.shuffle(order)
		order = append([]string{"animals"}, order...)
		for _, kind := range order {
			card := ActionCard{Kind: kind}
			for _, id := range d.Final[i] {
				selected, _ := actionDraftCard(id)
				if selected.Kind == kind {
					card = selected
				}
			}
			p.Actions = append(p.Actions, card)
		}
		for j := 0; j < 8; j++ {
			if id := s.draw(); id != "" {
				p.Hand = append(p.Hand, id)
			}
		}
		keep := 4
		reason := "开局从8张手牌保留4张；所有人确认后揭示展示区"
		if specialFor(p).ID == "lagoon" {
			if err := s.lagoonPerson(p); err != nil {
				return err
			}
			keep = len(p.Hand) - 4
			reason = "环礁湖：初始协会事务员搜寻人物赞助商后弃4张"
		}
		s.Pending = append(s.Pending, Choice{i, "keep", keep, reason})
	}
	s.ActionDraft = nil
	s.log("所有玩家完成行动卡轮抽；两张变体替换对应基础卡，动物卡第1槽，其余随机排列，全部I面。")
	return nil
}
