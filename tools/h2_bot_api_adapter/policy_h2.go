package main

import (
	"context"

	"arknova.training/internal/game"
	"arknova.training/pkg/heuristicv2"
)

// registerH2Presets binds Arkos-H2 presets (`h2-fast`, `h2-balanced`, `h2-strong`)
// directly to pkg/heuristicv2.AdviceWithContext.
func registerH2Presets(reg map[string]PresetSpec) {
	for _, item := range []struct {
		name   string
		preset heuristicv2.Preset
		desc   string
	}{
		{
			name:   "h2-fast",
			preset: heuristicv2.PresetH2Fast,
			desc:   "Arkos-H2 Fast (Path B bounded 2.2 residual + Layer 1 closure + public threat probe)",
		},
		{
			name:   "h2-balanced",
			preset: heuristicv2.PresetH2Balanced,
			desc:   "Arkos-H2 Balanced (Path B bounded 2.2 residual + Layer 2 beam + public threat probe)",
		},
		{
			name:   "h2-strong",
			preset: heuristicv2.PresetH2Strong,
			desc:   "Arkos-H2 Strong (Path B bounded 2.2 residual + Layer 2/3 selective beam + endgame race)",
		},
	} {
		p := item.preset
		reg[item.name] = PresetSpec{
			Name:        item.name,
			Description: item.desc,
			Available:   true,
			Advice: func(ctx context.Context, st *game.State, viewer, limit int) (game.Advice, error) {
				return heuristicv2.AdviceWithContext(ctx, st, viewer, limit, p, "en")
			},
		}
	}
}

func currentH2Status() heuristicv2.EngineModeStatus {
	return heuristicv2.ModeMaskStatus()
}
