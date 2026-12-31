# `h2_bot_api_adapter` — Cross-Engine G6 Calibration HTTP Adapter

Standalone pure-CPU Go HTTP adapter bridging `pkg/heuristicv2` (and `pkg/legacyfull` for comparison) to `arkos_bot_api`'s cross-engine paired mirror match protocol (`POST /choose_action`), enabling objective G6 calibration against `Arkos 2.0 / 2.2` and `Arkos 1.9 / 2.2 Universal`.

## Architecture

1. **Strict Zero-Leakage State Bridge (`protocol.go`, `state_bridge.go`, `mappings.go`)**:
   - Reconstructs a clean Go `*game.State` solely from `arkos_bot_api`'s zero-leak `observation`, `config`, `legal_actions`, and `history_keys`.
   - Structurally ignores any hidden fields (`deck`, `final_deck`, `base_project_deck`, `config.seed`, opponent `hand` / `final_cards` / `stored_cards` / `action_draft.packets` / `kept`).
   - Populates hidden piles and opponent zones with deterministic, distinct, non-wave neutral dummy card IDs (disjoint from all visible cards) so Go lookahead never crashes on multi-card Break discards or triggers false wave cascades.
   - Maps all 25 maps, 15 bonus tiles, 9 universities, building kinds (`aviary` ↔ `large_bird_aviary`, `tunnel`), association tasks, and 0-based Rust ↔ 1-based Go building IDs bidirectionally.

2. **Canonical `Command ↔ action_key` Translator (`translator.go`)**:
   - Matches ranked Go policy recommendations against verbatim `legal_actions` across all phases: `ActionDraft`, `SetupKeep` (including Map 14 Lagoon 9→5), `Turn`, `Build` (permuted cell footprints, Build 1/2 `build_extra`, Engineer, free/sponsor buildings), `Animals` (`play`/`play_display`, aquarium allocations, flock, camouflage/waiver/extra-payment modifiers, Waza small), `Sponsors` (`sponsors_mode`, `break`, `sponsor_discount`, variants 1/3/4, `paid_sponsor`), `Cards` (`deck`/`display`/`snap`/`snap_two`/`digging`/`cards_4` clever), `Association` (all tasks, `extra_workers`, substitutions, release sources, map-cube `token` bonus scoring), `Break`, `Endgame`, and base-game / special map frames.
   - Maintains a bounded per-`game_id` turn-plan cache (validated against `history_keys`) so root Go `turn` plans carry seamlessly into immediate Rust sub-frames (`turn → act_build / act_animals / sponsors_mode → act_sponsors / act_cards / act_association`).
   - Records per-frame exact-match, turn-plan, ranked, relaxed, semantic-fallback, and safe-fallback telemetry (exposed on `GET /health` & `GET /stats`, with optional stderr fallback logging) so zero silent mismatches occur.

## Build & Test (Pure CPU)

```powershell
cd C:\Temp\arkos-arknova-ai-sync\tools\h2_bot_api_adapter
go test -tags fastclone -v ./...
go build -tags fastclone -o h2_bot_api_adapter.exe .
```

## Running the HTTP Server

```powershell
# Run with Arkos-H2 Balanced (default) or any supported preset
.\h2_bot_api_adapter.exe --host 127.0.0.1 --port 18910 --preset h2-balanced
# Supported presets: legacy-full | h2-fast | h2-balanced | h2-strong
```

### Endpoints

| Method & Path | Description |
| :--- | :--- |
| `GET /health`, `GET /stats` | Health check, active/available presets, `zero_leakage: true`, and live per-frame match/fallback telemetry |
| `POST /choose_action` | Accepts `arkos_bot_api` `{game_id, seat, config, observation, legal_actions, history_keys}` and returns `{action_key, action_idx, match_kind, preset, frame, latency_ms}` |

## Paired Mirror Calibration vs Arkos 2.0 / 2.2 (G6)

```bash
# In terminal 1: start the Go adapter
./h2_bot_api_adapter --host 127.0.0.1 --port 18910 --preset h2-balanced

# In terminal 2: run paired mirror deals on clean seeds (NEVER Sacred Holdout!)
python -m arkos_bot_api.match_runner \
  --arkos-model 2.0 --arkos-preset low \
  --external-http http://127.0.0.1:18910/choose_action \
  --external-name arkos-h2-balanced \
  --deals 20 --seed-base 20478000 --maps map0,plana,plan1a,plan13
```
