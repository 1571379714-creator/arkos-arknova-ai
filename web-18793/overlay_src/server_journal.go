package server

import (
	"fmt"

	"arknova.training/internal/game"
)

func (r *Room) journal() []game.JournalEntry {
	if len(r.History) == len(r.Events)+1 {
		return journalHistory(r.History, r.Events)
	}
	// Newly created exercise rooms build their first checkpoint lazily.
	if r.State != nil && len(r.Events) == 0 {
		return journalHistory([]*game.State{r.State}, nil)
	}
	return []game.JournalEntry{}
}

// Reconstruct from the same checkpoints and immutable event sequence used by
// undo/replay. Messages are the public text exposed by State.Project; private
// commands, hands, objectives, and resolution inputs are never journal sources.
func journalHistory(history []*game.State, events []game.Event) []game.JournalEntry {
	entries := []game.JournalEntry{}
	if len(history) != len(events)+1 {
		return entries
	}
	bySeq := map[int][]int{}
	appendMessages := func(seq int, messages []string) {
		for _, message := range messages {
			index := len(entries)
			ordinal := len(bySeq[seq])
			entries = append(entries, game.JournalEntry{ID: fmt.Sprintf("%d:%d", seq, ordinal), Seq: seq, Message: message})
			bySeq[seq] = append(bySeq[seq], index)
		}
	}
	markUndone := func(seq, at int) {
		for _, index := range bySeq[seq] {
			if !entries[index].Undone {
				entries[index].Undone = true
				entries[index].UndoneAt = at
			}
		}
	}
	// Follow effective ancestry, so later undos never mark a discarded branch
	// twice or treat an earlier undo notice as an action to be redone.
	head := func(at int) int {
		for at > 0 {
			e := events[at-1]
			if e.UndoTo == nil || e.ObjectiveOnly {
				break
			}
			at = *e.UndoTo
		}
		return at
	}
	appendMessages(0, history[0].Messages)
	for i, event := range events {
		seq := i + 1
		before := history[i]
		if event.UndoTo != nil {
			if event.ObjectiveOnly {
				// Only this player's objective choice is reverted. Other players'
				// simultaneous selections and public messages remain valid.
				markUndone(*event.UndoTo+1, seq)
			} else {
				for h := head(i); h > *event.UndoTo; h = head(h - 1) {
					markUndone(h, seq)
				}
				before = history[*event.UndoTo]
			}
			message := "已撤回上一步，原记录保留并标记为已撤回。"
			if event.ObjectiveOnly {
				message = "已撤回自己的终局计分卡牌选择。"
			} else if isForceUndoMode(event.Command.Mode) {
				if event.Command.Choice == "approved" {
					message = "经全体真人对手同意，已强制撤回（跨过不可撤回节点），原记录保留并标记为已撤回。"
				} else {
					message = "已强制撤回（跨过不可撤回节点），原记录保留并标记为已撤回。"
				}
			} else if event.Command.Mode == "turn" {
				message = "已重置可撤回部分，原记录保留并标记为已撤回。"
			} else if event.Command.Mode == "venom-restart" {
				message = "已修订本回合，原记录保留并标记为已撤回。"
			}
			appendMessages(seq, []string{message})
		}
		// State.log is append-only within a branch; ordinary undo switches the
		// baseline above to its restored checkpoint. Using positions keeps equal
		// messages distinct and avoids rescanning every cumulative message prefix.
		after := history[seq].Messages
		appendMessages(seq, after[min(len(before.Messages), len(after)):])
	}
	return entries
}
