"""Persistent WSL2 ROCm GPU + 8-worker SearchV2 inference worker for U286M (ema_286M.pt).

Invoked lazily from Windows `py_room_worker.py` strictly for 2-player Marine Worlds
Action Draft Map 0 (standard non-peaceful) games. Keeps one `FastPolicyEvaluator` and
one 8-worker `PoolRolloutEngine` warm across requests and exits cleanly on stdin EOF.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import pickle
import sys
from pathlib import Path
from typing import Any


def _to_repo_root() -> Path:
    here = Path(__file__).resolve()
    env_p = os.environ.get("ARKNOVA_ORACLE_ROOT")
    if env_p:
        return Path(env_p).expanduser().resolve()
    bundled = here.parents[3] / "oracle" / "python-marine-draft"
    if bundled.is_dir():
        return bundled
    return here.parents[4] / "research" / "python-marine-draft-20261114"


def _hydrate_research_state(st: Any) -> None:
    """Adapt a pickled work/runtime State instance to research/arknova expectations."""
    st.cached_options = None
    st._cached_legal = None
    st._enc_deck_cache = None
    st._enc_disc_cache = None
    st.cache_options = False
    st.log = None
    st.ledger = None
    for pl in st.players:
        if hasattr(pl, "_icons"):
            delattr(pl, "_icons")
        zoo = pl.zoo
        if not hasattr(zoo, "_map_ver"):
            zoo._map_ver = 0
        if not hasattr(zoo, "_aquariums"):
            zoo._sync_masks()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--repo", default=str(_to_repo_root()))
    args = parser.parse_args()

    repo = Path(args.repo).resolve()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    if hasattr(os, "nice"):
        try:
            os.nice(10)
        except OSError:
            pass

    from arknova import engine, state as S
    from arknova.rl import fast_rollout as FR
    from arknova.rl.search_v2 import SearchV2Bot, preset_search_v2_config

    evaluator = FR.FastPolicyEvaluator(args.checkpoint, device=args.device)
    pool = (
        FR.PoolRolloutEngine(
            evaluator,
            num_workers=int(args.workers),
            nice_inc=0,
            target_batch=512,
            max_chunk=512,
        )
        if int(args.workers) > 0
        else FR.LocalRolloutEngine(evaluator, target_batch=256, max_chunk=512)
    )
    bots: dict[str, SearchV2Bot] = {}

    def _get_bot(preset: str) -> SearchV2Bot:
        key = preset if preset in ("endgame_only", "fast", "balanced", "strong_30s") else "strong_30s"
        bot = bots.get(key)
        if bot is None:
            bot = SearchV2Bot(evaluator, pool, preset_search_v2_config(key), seed=20261205)
            bots[key] = bot
        return bot

    sys.stdout.write(json.dumps({"ready": True, "device": str(evaluator.device)}) + "\n")
    sys.stdout.flush()

    try:
        for line in sys.stdin:
            raw = line.strip()
            if not raw:
                continue
            try:
                req = json.loads(raw)
                op = req.get("op")
                if op == "ping":
                    resp: dict[str, Any] = {"ok": True}
                elif op == "choose":
                    st = pickle.loads(base64.b64decode(req["state_b64"]))
                    caller_keys = pickle.loads(base64.b64decode(req["caller_keys_b64"]))
                    _hydrate_research_state(st)

                    res_opts = engine.legal_options(st)
                    key_to_res = {o.key: o for o in res_opts}
                    exact_match = (
                        len(caller_keys) == len(res_opts)
                        and set(caller_keys) == set(key_to_res.keys())
                    )
                    need_search = bool(req.get("need_search"))
                    preset = str(req.get("preset") or "strong_30s")

                    if need_search and len(caller_keys) > 1 and exact_match:
                        chosen_opt, info = _get_bot(preset).choose_with_info(st)
                        resp = {
                            "ok": True,
                            "chosen_key_b64": base64.b64encode(pickle.dumps(chosen_opt.key)).decode("ascii"),
                            "info": info,
                        }
                    else:
                        eval_opts = [key_to_res.get(k, S.Option(k)) for k in caller_keys]
                        probs_list, val = evaluator.eval_single(st, eval_opts, need_value=True)
                        best_idx = max(range(len(caller_keys)), key=probs_list.__getitem__) if caller_keys else 0
                        best_key = caller_keys[best_idx] if caller_keys else None
                        resp = {
                            "ok": True,
                            "probs": [float(x) for x in probs_list],
                            "val": float(val),
                            "chosen_key_b64": base64.b64encode(pickle.dumps(best_key)).decode("ascii"),
                            "info": {"mode": "fast", "exact_match": exact_match},
                        }
                else:
                    resp = {"ok": False, "error": f"Unknown op: {op}"}
            except Exception as exc:
                resp = {"ok": False, "error": str(exc)}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    finally:
        pool.close()


if __name__ == "__main__":
    main()
