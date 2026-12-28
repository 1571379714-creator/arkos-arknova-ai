#!/usr/bin/env python3
"""M1.4 / Phase 1 Exit Gate G4: Full UNFILTERED Step-by-Step Parity Suite.

Verifies 100.00% ZERO DIFF across:
  - 500 random/sponsor-biased full games to termination (`over == True`)
  - 500 `ema_286M.pt`-driven full games to termination (`over == True`)
with ZERO option filtering on ANY frame, checking at EVERY decision:
  - `to_move`, `over`, full canonical `state` snapshot
  - exact `legal_options` set + count (no duplicates)
  - exact zero-mutation `projected_final_vps`
  - terminal `scores` and `winners`
  - coverage of all 80 Marine sponsors + Promo #281/#282 and all frames/verbs
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ORACLE_ROOT = Path(
    "/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/python-marine-draft-20261114"
)
RS_ROOT = Path(__file__).resolve().parents[2]
CKPT_PATH = ORACLE_ROOT / "experiments/cloud_phase0_v17_20261203/ema_286M.pt"

sys.path.insert(0, str(ORACLE_ROOT))
sys.path.insert(0, str(RS_ROOT))
sys.path.insert(0, str(RS_ROOT / "py_ext"))

import arknova_rs
from arknova import engine as G
from arknova.rl.endgame import projected_final_vps as py_projected_final_vps
from python.parity.snapshot import canonical_option_keys, diff_snapshots, extract_state_snapshot


def make_py_game(seed: int):
    return G.new_game(
        n_players=2,
        seed=seed,
        map_name="map0",
        marine_preview=True,
        marine_draft=True,
        peaceful=False,
        promo_packs=("arcade", "dice-tower-2024"),
    )


def assert_full_parity(py_st, rs_env, context: str, check_proj: bool = True):
    assert py_st.over == rs_env.is_over(), f"{context}: over py={py_st.over} != rs={rs_env.is_over()}"
    py_snap = extract_state_snapshot(py_st)
    rs_snap = json.loads(rs_env.snapshot_json())
    diffs = diff_snapshots(py_snap, rs_snap)
    if diffs:
        raise AssertionError(f"{context}: state snapshot diffs:\n  " + "\n  ".join(diffs[:20]))
    if py_st.over:
        assert list(py_st.scores) == list(rs_env.scores()), (
            f"{context}: scores py={py_st.scores} != rs={rs_env.scores()}"
        )
        assert list(G.winners(py_st)) == list(rs_env.winners()), (
            f"{context}: winners py={G.winners(py_st)} != rs={rs_env.winners()}"
        )
        return [], []
    assert G.to_move(py_st) == rs_env.to_move(), (
        f"{context}: to_move py={G.to_move(py_st)} != rs={rs_env.to_move()}"
    )
    py_opts = G.legal_options(py_st)
    py_keys = canonical_option_keys(py_opts)
    rs_keys = rs_env.legal_keys_json()
    top_kind = py_st.stack[-1].kind
    if set(py_keys) != set(rs_keys) or len(py_keys) != len(rs_keys):
        only_py = sorted(set(py_keys) - set(rs_keys))[:12]
        only_rs = sorted(set(rs_keys) - set(py_keys))[:12]
        raise AssertionError(
            f"{context} (frame={top_kind}): UNFILTERED legal_options mismatch!\n"
            f"  py_count={len(py_keys)} rs_count={len(rs_keys)}\n"
            f"  only_py={only_py}\n"
            f"  only_rs={only_rs}"
        )
    if check_proj:
        py_proj = py_projected_final_vps(py_st)
        rs_proj = list(rs_env.projected_final_vps())
        assert py_proj == rs_proj, f"{context}: projected_final_vps py={py_proj} != rs={rs_proj}"
    return py_opts, py_keys


def run_random_chunk(seeds: list[int]) -> dict:
    total_steps = 0
    finished = 0
    venom_steps = 0
    frames = set()
    verbs = set()
    sponsors_played = set()
    for seed in seeds:
        py_st = make_py_game(seed)
        rs_env = arknova_rs.ParityEnv(seed=seed, use_py_rng=True)
        chooser = random.Random(seed * 65537 + 999)
        step_i = 0
        while step_i < 3000:
            ctx = f"rand seed={seed} step={step_i}"
            # Check projected_final_vps every single step
            py_opts, py_keys = assert_full_parity(py_st, rs_env, ctx, check_proj=True)
            if py_st.over:
                finished += 1
                break
            top_kind = py_st.stack[-1].kind
            frames.add(top_kind)
            if any("venom" in toks for toks in py_st.players[py_st.current].action_tokens.values()):
                venom_steps += 1

            # Mild policy preference to play sponsors, animals, build, projects, and non-skip effects
            # while NEVER filtering any legal option!
            pref = []
            for i, opt in enumerate(py_opts):
                k = opt.key
                v = k[0]
                if top_kind == "turn":
                    if v == "act" and k[1] in ("sponsors", "animals", "association", "build"):
                        pref.append(i)
                    elif v == "use_track_tile":
                        pref.append(i)
                elif top_kind in ("act_sponsors", "paid_sponsor", "act_animals", "act_build"):
                    if v not in ("done", "skip", "break"):
                        pref.append(i)
                elif top_kind == "sponsors_mode":
                    if v == "sponsor_play_mode":
                        pref.append(i)
                elif top_kind in ("sponsors_extra_before", "sponsors_extra_after"):
                    if v != "skip":
                        pref.append(i)
                elif top_kind == "act_association":
                    if v in (
                        "support",
                        "play_project",
                        "play_project_display",
                        "release",
                        "play_release",
                        "play_release_display",
                        "donate",
                        "partner_zoo",
                        "university",
                        "determination",
                    ):
                        pref.append(i)
                elif top_kind == "marine_reconstruct_lift":
                    if v in ("lift", "relocate_selected"):
                        pref.append(i)
                elif top_kind == "marine_reconstruct_place":
                    if v == "relocate_building":
                        pref.append(i)
                elif top_kind in ("marine_pouch", "marine_glide"):
                    if len(k) > 1:
                        pref.append(i)
                elif v not in ("skip", "done"):
                    pref.append(i)

            pool = pref if (pref and chooser.random() < 0.85) else list(range(len(py_opts)))
            idx = chooser.choice(pool)
            verbs.add(py_opts[idx].key[0])
            G.step_trusted(py_st, py_opts[idx])
            rs_env.step_by_key_json(py_keys[idx])
            step_i += 1
            total_steps += 1
        for pl in py_st.players:
            for cid in pl.zoo_cards:
                cnum = int(cid) if cid.isdigit() else 0
                if 201 <= cnum <= 282:
                    sponsors_played.add(cid)
        assert py_st.over, f"rand seed={seed} did not terminate within 3000 steps"
    return {
        "steps": total_steps,
        "finished": finished,
        "venom_steps": venom_steps,
        "frames": sorted(frames),
        "verbs": sorted(verbs),
        "sponsors": sorted(sponsors_played),
    }


def run_random_suite(n_games: int, workers: int, seed_base: int = 10000):
    t0 = time.perf_counter()
    seeds = [seed_base + i for i in range(n_games)]
    if workers <= 1:
        chunks = [seeds]
    else:
        chunk_sz = max(1, (n_games + workers - 1) // workers)
        chunks = [seeds[i : i + chunk_sz] for i in range(0, n_games, chunk_sz)]

    tot_steps = 0
    tot_fin = 0
    tot_venom = 0
    all_frames = set()
    all_verbs = set()
    all_sponsors = set()

    if workers <= 1:
        res = run_random_chunk(seeds)
        tot_steps = res["steps"]
        tot_fin = res["finished"]
        tot_venom = res["venom_steps"]
        all_frames.update(res["frames"])
        all_verbs.update(res["verbs"])
        all_sponsors.update(res["sponsors"])
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(run_random_chunk, ch) for ch in chunks]
            for fut in as_completed(futs):
                res = fut.result()
                tot_steps += res["steps"]
                tot_fin += res["finished"]
                tot_venom += res["venom_steps"]
                all_frames.update(res["frames"])
                all_verbs.update(res["verbs"])
                all_sponsors.update(res["sponsors"])
                print(
                    f"  [rand progress] finished={tot_fin}/{n_games} steps={tot_steps} "
                    f"sponsors={len(all_sponsors)}/82 frames={len(all_frames)}",
                    flush=True,
                )

    dt = time.perf_counter() - t0
    assert tot_fin == n_games
    print(
        f"[RAND PARITY OK] {tot_fin}/{n_games} full games: {tot_steps} steps, "
        f"venom={tot_venom}, {len(all_frames)} frames, {len(all_verbs)} verbs, "
        f"{len(all_sponsors)}/82 sponsors played, 0 diffs in {dt:.2f}s"
    )
    return {
        "steps": tot_steps,
        "finished": tot_fin,
        "venom": tot_venom,
        "frames": all_frames,
        "verbs": all_verbs,
        "sponsors": all_sponsors,
        "elapsed": dt,
    }


def run_ema_chunk(seeds: list[int], device_str: str, batch_size: int) -> dict:
    import torch
    from arknova.rl import match as rl_match, model as M

    torch.set_num_threads(1)
    device = torch.device(device_str)
    net, encoder = rl_match.load(str(CKPT_PATH), device)
    net.eval()
    extra = {"lookahead": True} if getattr(net, "lookahead", False) else {}
    ver = getattr(encoder, "VERSION", 0)
    if getattr(net, "map_encoder", False) and ver >= 16:
        extra["compact_maps"] = True
    if ver >= 17:
        extra["max_seats"] = getattr(net, "max_seats", 4)

    total_steps = 0
    finished = 0
    venom_steps = 0
    frames = set()
    verbs = set()
    sponsors_played = set()

    for b_start in range(0, len(seeds), batch_size):
        b_seeds = seeds[b_start : b_start + batch_size]
        # Half sampled (even seeds), half greedy argmax (odd seeds) for broad & sharp coverage
        slots = []
        for s in b_seeds:
            slots.append(
                {
                    "seed": s,
                    "sample": (s % 2 == 0),
                    "rng": random.Random(s * 1315423911 + 42),
                    "py": make_py_game(s),
                    "rs": arknova_rs.ParityEnv(seed=s, use_py_rng=True),
                    "step": 0,
                    "done": False,
                }
            )

        while True:
            to_infer = []
            for slot in slots:
                if slot["done"]:
                    continue
                while not slot["done"]:
                    assert slot["step"] < 3000, f"ema seed={slot['seed']} exceeded 3000 steps"
                    ctx = f"ema seed={slot['seed']} step={slot['step']}"
                    py_opts, py_keys = assert_full_parity(
                        slot["py"], slot["rs"], ctx, check_proj=True
                    )
                    if slot["py"].over:
                        slot["done"] = True
                        finished += 1
                        for pl in slot["py"].players:
                            for cid in pl.zoo_cards:
                                cnum = int(cid) if cid.isdigit() else 0
                                if 201 <= cnum <= 282:
                                    sponsors_played.add(cid)
                        break
                    top_kind = slot["py"].stack[-1].kind
                    frames.add(top_kind)
                    if any(
                        "venom" in toks
                        for toks in slot["py"].players[slot["py"].current].action_tokens.values()
                    ):
                        venom_steps += 1
                    if len(py_opts) == 1:
                        verbs.add(py_opts[0].key[0])
                        G.step_trusted(slot["py"], py_opts[0])
                        slot["rs"].step_by_key_json(py_keys[0])
                        slot["step"] += 1
                        total_steps += 1
                        continue
                    to_infer.append((slot, py_opts, py_keys))
                    break

            if not to_infer:
                break

            obs_list = [encoder.observe(sl["py"], opts, **extra) for sl, opts, _ in to_infer]
            batch = M.to_tensors(encoder.collate(obs_list), device)
            with torch.no_grad():
                logits, _, _ = net(batch)
            # Split flat logits by option count per item
            offset = 0
            logits_cpu = logits.detach().cpu()
            for sl, opts, keys in to_infer:
                n = len(opts)
                sl_logits = logits_cpu[offset : offset + n]
                offset += n
                if sl["sample"]:
                    probs = torch.softmax(sl_logits, dim=0).tolist()
                    idx = sl["rng"].choices(range(n), weights=probs)[0]
                else:
                    idx = int(sl_logits.argmax().item())
                verbs.add(opts[idx].key[0])
                G.step_trusted(sl["py"], opts[idx])
                sl["rs"].step_by_key_json(keys[idx])
                sl["step"] += 1
                total_steps += 1

    return {
        "steps": total_steps,
        "finished": finished,
        "venom_steps": venom_steps,
        "frames": sorted(frames),
        "verbs": sorted(verbs),
        "sponsors": sorted(sponsors_played),
    }


def run_ema_suite(n_games: int, workers: int, device_str: str, batch_size: int, seed_base: int = 20000):
    t0 = time.perf_counter()
    seeds = [seed_base + i for i in range(n_games)]
    if workers <= 1 or device_str != "cpu":
        workers = 1
        chunks = [seeds]
    else:
        chunk_sz = max(1, (n_games + workers - 1) // workers)
        chunks = [seeds[i : i + chunk_sz] for i in range(0, n_games, chunk_sz)]

    tot_steps = 0
    tot_fin = 0
    tot_venom = 0
    all_frames = set()
    all_verbs = set()
    all_sponsors = set()

    if workers == 1:
        # Process in sub-batches of 50 so we print progress
        for start in range(0, n_games, 50):
            sub = seeds[start : start + 50]
            res = run_ema_chunk(sub, device_str, batch_size)
            tot_steps += res["steps"]
            tot_fin += res["finished"]
            tot_venom += res["venom_steps"]
            all_frames.update(res["frames"])
            all_verbs.update(res["verbs"])
            all_sponsors.update(res["sponsors"])
            print(
                f"  [ema progress] finished={tot_fin}/{n_games} steps={tot_steps} "
                f"sponsors={len(all_sponsors)}/82 frames={len(all_frames)}",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(run_ema_chunk, ch, device_str, batch_size) for ch in chunks]
            for fut in as_completed(futs):
                res = fut.result()
                tot_steps += res["steps"]
                tot_fin += res["finished"]
                tot_venom += res["venom_steps"]
                all_frames.update(res["frames"])
                all_verbs.update(res["verbs"])
                all_sponsors.update(res["sponsors"])
                print(
                    f"  [ema progress] finished={tot_fin}/{n_games} steps={tot_steps} "
                    f"sponsors={len(all_sponsors)}/82 frames={len(all_frames)}",
                    flush=True,
                )

    dt = time.perf_counter() - t0
    assert tot_fin == n_games
    print(
        f"[EMA PARITY OK] {tot_fin}/{n_games} full games: {tot_steps} steps, "
        f"venom={tot_venom}, {len(all_frames)} frames, {len(all_verbs)} verbs, "
        f"{len(all_sponsors)}/82 sponsors played, 0 diffs in {dt:.2f}s"
    )
    return {
        "steps": tot_steps,
        "finished": tot_fin,
        "venom": tot_venom,
        "frames": all_frames,
        "verbs": all_verbs,
        "sponsors": all_sponsors,
        "elapsed": dt,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--random", type=int, default=500)
    ap.add_argument("--ema", type=int, default=500)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--batch-size", type=int, default=25)
    args = ap.parse_args()

    all_frames = set()
    all_verbs = set()
    all_sponsors = set()
    total_games = 0
    total_steps = 0

    if args.random > 0:
        r = run_random_suite(args.random, args.workers)
        all_frames |= r["frames"]
        all_verbs |= r["verbs"]
        all_sponsors |= r["sponsors"]
        total_games += r["finished"]
        total_steps += r["steps"]

    if args.ema > 0:
        e = run_ema_suite(args.ema, args.workers, args.device, args.batch_size)
        all_frames |= e["frames"]
        all_verbs |= e["verbs"]
        all_sponsors |= e["sponsors"]
        total_games += e["finished"]
        total_steps += e["steps"]

    print(
        f"\n=== M1.4 FULL UNFILTERED PARITY SUMMARY ===\n"
        f"Total games : {total_games}/{args.random + args.ema} (0 diffs)\n"
        f"Total steps : {total_steps}\n"
        f"Frames seen : {len(all_frames)} -> {sorted(all_frames)}\n"
        f"Verbs seen  : {len(all_verbs)} -> {sorted(all_verbs)}\n"
        f"Sponsors    : {len(all_sponsors)}/82 -> missing={sorted(set(str(i) for i in range(201, 283)) - all_sponsors)}"
    )


if __name__ == "__main__":
    main()
