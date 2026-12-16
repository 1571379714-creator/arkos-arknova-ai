#!/usr/bin/env python3
"""Universal Multi-Seat (2P/3P/4P) x Multi-Ruleset (Base/Marine/Draft/Peaceful/Promo) x 25-Map
Head-to-Head Evaluator supporting BOTH:
  - `v18` `FastArkNovaPPONet` (`max_seats=2` or `max_seats=4`: Arkos 1.8 Omni 3B, Arkos 1.9 Universal)
  - `v16` `ArkNovaNet` (`ema_289M.pt`: active 1.6 Universal on port 18793!)

Runs batched paired games with full seat rotation (2P: 2 perms, 3P: 3 perms, 4P: 4 perms per deal)
and reports: WR, HybridScore (zero-sum), AvgRank, AvgVP, PairedVP, AvgT, EF=(VP+114)/T, fail, trunc.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

U19_ROOT = Path(os.environ.get("ARKNOVA_RS_ROOT", "/root/arknova-rs-u19"))
ORACLE_ROOT = Path(
    os.environ.get(
        "ARKNOVA_ORACLE_ROOT",
        "/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/python-marine-draft-20261114",
    )
)
for p in (str(U19_ROOT / "py_pkg"), str(U19_ROOT), str(ORACLE_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import arknova_rs
from arknova import cards as py_cards, engine as py_engine
from arknova.rl import match as py_match, model as py_model
from python.parity.snapshot import canonical_option_keys
from python.ppo.model_ppo import load_ppo_checkpoint


ALL_25 = [
    "map0", "plana", "plant1",
    "plan1", "plan2", "plan3", "plan4", "plan5", "plan6", "plan7", "plan8",
    "plan1a", "plan2a", "plan3a", "plan4a", "plan5a", "plan6a", "plan7a", "plan8a",
    "plan9", "plan10", "plan11", "plan12", "plan13", "plan14",
]
MAPS_10 = ["map0", "plana", "plan1a", "plan2a", "plan3a", "plan4a", "plan5a", "plan6a", "plan7a", "plan8a"]
MAPS_EXP7 = ["plant1", "plan9", "plan10", "plan11", "plan12", "plan13", "plan14"]


def hybrid_rank_score(scores: list[int], tiebreaks: list[int]) -> tuple[list[float], list[float]]:
    n = len(scores)
    slots = {
        2: [1.0, -1.0],
        3: [1.0, -0.3, -0.7],
        4: [1.0, -1.0 / 15.0, -5.0 / 15.0, -9.0 / 15.0],
    }[n]
    order = sorted(range(n), key=lambda i: (scores[i], tiebreaks[i]), reverse=True)
    outs = [0.0] * n
    ranks = [0.0] * n
    i = 0
    while i < n:
        key = (scores[order[i]], tiebreaks[order[i]])
        j = i + 1
        while j < n and (scores[order[j]], tiebreaks[order[j]]) == key:
            j += 1
        avg_s = sum(slots[r] for r in range(i, j)) / (j - i)
        avg_r = sum(r + 1 for r in range(i, j)) / (j - i)
        for r in range(i, j):
            outs[order[r]] = avg_s
            ranks[order[r]] = avg_r
        i = j
    return outs, ranks


class AgentWrapper:
    def __init__(self, ckpt_path: str, device: torch.device, label: str = ""):
        self.path = str(ckpt_path)
        self.label = label or Path(ckpt_path).stem
        self.device = device
        raw = torch.load(self.path, map_location="cpu", weights_only=False)
        if "ppo_schema_version" in raw and "cfg" in raw:
            self.kind = "v18"
            self.net, self.meta = load_ppo_checkpoint(self.path, device, use_ema=True)
            self.net.eval()
            self.max_seats = int(self.net.max_seats)
            self.encoder = None
        else:
            self.kind = "v16"
            self.net, self.encoder = py_match.load(self.path, device)
            self.net.eval()
            self.max_seats = int(getattr(self.net, "max_seats", 4))
            self.meta = {"version": raw.get("version", 16), "decisions": raw.get("decisions", 0)}

    @torch.inference_mode()
    def choose_batch(self, items: list[dict[str, Any]], use_bf16: bool = True) -> list[int]:
        if not items:
            return []
        if self.kind == "v16":
            enc = self.encoder
            extra: dict[str, Any] = {}
            if getattr(self.net, "lookahead", False):
                extra["lookahead"] = True
            if getattr(self.net, "map_encoder", False) and getattr(enc, "VERSION", 0) >= 16:
                extra["compact_maps"] = True
            if getattr(enc, "VERSION", 0) >= 17:
                extra["max_seats"] = self.max_seats
            obs_list = [enc.observe(it["py_st"], it["py_opts"], **extra) for it in items]
            batch = py_model.to_tensors(enc.collate(obs_list), self.device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and self.device.type == "cuda")):
                logits, _, _ = self.net(batch, need_value=False)
            out = []
            for part in torch.split(logits.float(), batch["counts"].tolist()):
                out.append(int(part.argmax().item()))
            return out
        else:
            # Batch v18 observations directly from Rust ParityEnv
            obs_list = [
                it["rs_env"].encode_v17(
                    privileged=False,
                    max_seats=self.max_seats,
                    compact_option_cells=True,
                    omit_option_effects=True,
                    v18_housing=True,
                )
                for it in items
            ]
            # Collate unpacked v18 batch cleanly
            counts_list = [int(o["option_words"].shape[0]) for o in obs_list]
            owners = np.concatenate([np.full(c, i, dtype=np.int64) for i, c in enumerate(counts_list)])
            keys = list(obs_list[0].keys())
            batch: dict[str, torch.Tensor] = {}
            for k in keys:
                a0 = np.asarray(obs_list[0][k])
                if a0.ndim == 0:
                    continue
                arr = np.concatenate([np.asarray(o[k]) for o in obs_list], axis=0)
                batch[k] = torch.from_numpy(arr).to(self.device)
            batch["counts"] = torch.tensor(counts_list, dtype=torch.long, device=self.device)
            batch["owner"] = torch.from_numpy(owners).to(self.device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and self.device.type == "cuda")):
                logp, _, _ = self.net.forward_act(batch, need_value=False)
            logp = logp.float()
            out = []
            for part in torch.split(logp, counts_list):
                out.append(int(part.argmax().item()))
            return out


def _advance_forced(g: dict[str, Any]) -> None:
    rs_env = g["rs_env"]
    py_st = g["py_st"]
    while not rs_env.is_over():
        rs_keys = rs_env.legal_keys_json()
        if len(rs_keys) != 1:
            g["rs_keys"] = rs_keys
            if py_st is not None:
                py_opts = py_engine.legal_options(py_st)
                py_keys = canonical_option_keys(py_opts)
                g["py_opts"] = py_opts
                g["py_keys"] = py_keys
            return
        rs_env.step_by_key_json(rs_keys[0])
        if py_st is not None:
            py_opts = py_engine.legal_options(py_st)
            py_engine.step(py_st, py_opts[0])


def run_suite(
    agent_a: AgentWrapper,
    agent_b: AgentWrapper,
    *,
    n_players: int,
    ruleset: str,
    marine_draft: bool,
    peaceful: bool,
    promo_packs: str,
    maps: list[str],
    n_deals: int,
    seed_base: int,
    batch_games: int = 24,
    max_decisions_per_seat: int = 1200,
    two_vs_two: bool = False,
) -> dict[str, Any]:
    need_py = (agent_a.kind == "v16" or agent_b.kind == "v16")
    py_promos = py_cards.parse_promo_packs(promo_packs) if need_py else ()
    max_dec = max_decisions_per_seat * n_players

    # Build paired seat assignments for every deal
    schedule: list[tuple[int, list[str], list[int]]] = []
    for d in range(n_deals):
        deal_seed = seed_base + d
        m = maps[d % len(maps)]
        seat_maps = [m] * n_players
        if n_players == 4 and two_vs_two:
            # 2 copies of A + 2 copies of B, rotated across both pairs
            for rot in ([0, 0, 1, 1], [1, 1, 0, 0], [0, 1, 0, 1], [1, 0, 1, 0]):
                schedule.append((deal_seed, seat_maps, rot))
        else:
            # 1 copy of A vs (n_p - 1) copies of B, rotated across all n_p seats
            for a_seat in range(n_players):
                assign = [1] * n_players
                assign[a_seat] = 0
                schedule.append((deal_seed, seat_maps, assign))

    agents = [agent_a, agent_b]
    a_wins = 0.0
    a_hyb = 0.0
    a_rank = 0.0
    a_vp = 0.0
    b_vp = 0.0
    a_turns = 0.0
    b_turns = 0.0
    a_cnt = 0
    b_cnt = 0
    finished = 0
    truncated = 0
    failed = 0
    t0 = time.time()

    idx = 0
    while idx < len(schedule):
        chunk = schedule[idx : idx + batch_games]
        idx += len(chunk)
        active: list[dict[str, Any]] = []
        for deal_seed, seat_maps, assign in chunk:
            rs_env = arknova_rs.ParityEnv(
                seed=deal_seed,
                use_py_rng=need_py,
                map_name=seat_maps[0],
                seat_maps=seat_maps,
                n_players=n_players,
                ruleset=ruleset,
                marine_draft=marine_draft,
                peaceful=peaceful,
                promo_packs=promo_packs,
            )
            py_st = (
                py_engine.new_game(
                    n_players=n_players,
                    seed=deal_seed,
                    map_name=seat_maps[0],
                    marine_preview=(ruleset == "marine"),
                    marine_draft=marine_draft,
                    peaceful=peaceful,
                    seat_maps=seat_maps,
                    promo_packs=py_promos,
                )
                if need_py
                else None
            )
            g = {
                "rs_env": rs_env,
                "py_st": py_st,
                "assign": assign,
                "steps": 0,
            }
            _advance_forced(g)
            active.append(g)

        while active:
            by_agent: list[list[dict[str, Any]]] = [[], []]
            still = []
            for g in active:
                if g["rs_env"].is_over():
                    finished += 1
                    scores = list(g["rs_env"].scores())
                    snap = json.loads(g["rs_env"].snapshot_json())
                    turns_list = [int(pl["turns_taken"]) for pl in snap["players"]]
                    tb_list = [int(pl.get("projects_supported", len(pl.get("support_history", [])))) for pl in snap["players"]]
                    winners = set(g["rs_env"].winners())
                    outs, rnks = hybrid_rank_score(scores, tb_list)
                    for s, ag in enumerate(g["assign"]):
                        if ag == 0:
                            a_cnt += 1
                            a_vp += scores[s]
                            a_turns += turns_list[s]
                            a_hyb += outs[s]
                            a_rank += rnks[s]
                            if s in winners:
                                a_wins += 1.0 / len(winners)
                        else:
                            b_cnt += 1
                            b_vp += scores[s]
                            b_turns += turns_list[s]
                    continue
                if g["steps"] >= max_dec:
                    truncated += 1
                    continue
                tm = int(g["rs_env"].to_move())
                ag = g["assign"][tm]
                by_agent[ag].append(g)
                still.append(g)
            active = still
            if not active:
                break

            for ag_idx in (0, 1):
                grp = by_agent[ag_idx]
                if not grp:
                    continue
                picks = agents[ag_idx].choose_batch(grp)
                for g, pick in zip(grp, picks):
                    if agents[ag_idx].kind == "v16":
                        # Pick is index into py_opts -> match exact key for Rust
                        chosen_key = g["py_keys"][pick]
                        py_engine.step(g["py_st"], g["py_opts"][pick])
                        g["rs_env"].step_by_key_json(chosen_key)
                    else:
                        chosen_key = g["rs_keys"][pick]
                        g["rs_env"].step_by_key_json(chosen_key)
                        if g["py_st"] is not None:
                            py_i = g["py_keys"].index(chosen_key)
                            py_engine.step(g["py_st"], g["py_opts"][py_i])
                    g["steps"] += 1
                    _advance_forced(g)

    avg_a_vp = a_vp / max(1, a_cnt)
    avg_b_vp = b_vp / max(1, b_cnt)
    avg_a_t = a_turns / max(1, a_cnt)
    avg_b_t = b_turns / max(1, b_cnt)
    return {
        "n_players": n_players,
        "ruleset": ruleset,
        "draft": marine_draft,
        "peaceful": peaceful,
        "games": len(schedule),
        "finished": finished,
        "truncated": truncated,
        "failed": failed,
        "a_wr": a_wins / max(1, a_cnt),
        "a_hybrid": a_hyb / max(1, a_cnt),
        "a_rank": a_rank / max(1, a_cnt),
        "a_vp": avg_a_vp,
        "b_vp": avg_b_vp,
        "paired_vp": avg_a_vp - avg_b_vp,
        "a_turns": avg_a_t,
        "b_turns": avg_b_t,
        "a_ef": (avg_a_vp + 114.0) / max(1e-6, avg_a_t),
        "b_ef": (avg_b_vp + 114.0) / max(1e-6, avg_b_t),
        "elapsed_s": round(time.time() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-a", required=True)
    ap.add_argument("--ckpt-b", required=True)
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-deals", type=int, default=8)
    ap.add_argument("--seed-base", type=int, default=20261209)
    ap.add_argument("--batch-games", type=int, default=24)
    ap.add_argument("--suite", default="full", choices=["quick", "full", "2p_only"])
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ag_a = AgentWrapper(args.ckpt_a, dev, args.label_a)
    ag_b = AgentWrapper(args.ckpt_b, dev, args.label_b)
    print(f"Agent A ({ag_a.label}): kind={ag_a.kind} max_seats={ag_a.max_seats} | {ag_a.path}")
    print(f"Agent B ({ag_b.label}): kind={ag_b.kind} max_seats={ag_b.max_seats} | {ag_b.path}", flush=True)

    if args.suite == "2p_only":
        specs = [
            ("2P_Marine_Draft_10m", 2, "marine", True, False, "all", MAPS_10, args.n_deals, 0),
            ("2P_Marine_Draft_exp7", 2, "marine", True, False, "all", MAPS_EXP7, args.n_deals, 1000),
            ("2P_Base_25m", 2, "base", False, False, "all", ALL_25, args.n_deals, 2000),
        ]
    elif args.suite == "quick":
        specs = [
            ("2P_Marine_Draft_25m", 2, "marine", True, False, "all", ALL_25, args.n_deals, 0),
            ("2P_Base_25m", 2, "base", False, False, "all", ALL_25, args.n_deals, 1000),
            ("3P_Marine_Draft_25m", 3, "marine", True, False, "all", ALL_25, args.n_deals, 2000),
            ("4P_Marine_Draft_25m", 4, "marine", True, False, "all", ALL_25, args.n_deals, 3000),
            ("3P_Base_25m", 3, "base", False, False, "all", ALL_25, args.n_deals, 4000),
        ]
    else:
        specs = [
            ("2P_Marine_Draft_10m", 2, "marine", True, False, "all", MAPS_10, args.n_deals, 0),
            ("2P_Marine_Draft_exp7", 2, "marine", True, False, "all", MAPS_EXP7, args.n_deals, 1000),
            ("2P_Marine_NoDraft_25m", 2, "marine", False, False, "all", ALL_25, args.n_deals, 2000),
            ("2P_Base_25m", 2, "base", False, False, "none", ALL_25, args.n_deals, 3000),
            ("3P_Marine_Draft_25m", 3, "marine", True, False, "all", ALL_25, args.n_deals, 4000),
            ("3P_Base_25m", 3, "base", False, False, "none", ALL_25, args.n_deals, 5000),
            ("4P_Marine_Draft_25m", 4, "marine", True, False, "all", ALL_25, args.n_deals, 6000),
            ("4P_Base_25m", 4, "base", False, False, "none", ALL_25, args.n_deals, 7000),
        ]

    results = {}
    for name, np_, rs, dr, pf, pr, mps, nd, off in specs:
        if np_ > min(ag_a.max_seats, ag_b.max_seats):
            continue
        r = run_suite(
            ag_a, ag_b, n_players=np_, ruleset=rs, marine_draft=dr, peaceful=pf,
            promo_packs=pr, maps=mps, n_deals=nd, seed_base=args.seed_base + off,
            batch_games=args.batch_games,
        )
        results[name] = r
        print(
            f"  {name:24s} ({r['finished']:3d}/{r['games']:3d}g trunc={r['truncated']}) | "
            f"WR={r['a_wr']*100:5.1f}% | Hyb={r['a_hybrid']:+.3f} | Rank={r['a_rank']:.2f}/{np_} | "
            f"VP={r['a_vp']:+.1f} vs {r['b_vp']:+.1f} (dVP={r['paired_vp']:+.1f}) | "
            f"T={r['a_turns']:.1f} | EF={r['a_ef']:.3f} vs {r['b_ef']:.3f} ({r['elapsed_s']:.1f}s)",
            flush=True,
        )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
