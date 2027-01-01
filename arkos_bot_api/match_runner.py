"""Cross-engine paired mirror match runner (Arkos 2.2 / Universal 600M vs any external HTTP/Python/Arkos bot).

Computes paired mirror win rate (WR), mean VP margin (dVP +/- SE), turns (T),
scoring efficiency EF = (VP + 114) / T, and enforces zero-leak observations for external bots.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any, Optional, Sequence
import urllib.request

from .engine import ArkosEngine, normalize_action_key, sanitize_observation
from .models import REPO_ROOT


class ExternalBot:
    """Base interface for any external / third-party Ark Nova agent."""

    name: str = "external-bot"

    def select_action(
        self,
        *,
        game_id: str,
        seat: int,
        observation: dict[str, Any],
        legal_actions: list[str],
        history_keys: list[str],
        config: dict[str, Any],
    ) -> str:
        raise NotImplementedError


class RandomLegalBot(ExternalBot):
    """Uniform random legal baseline (for protocol smoke tests)."""

    def __init__(self, seed: int = 0, name: str = "random-legal") -> None:
        self.rng = random.Random(seed)
        self.name = name

    def select_action(
        self,
        *,
        game_id: str,
        seat: int,
        observation: dict[str, Any],
        legal_actions: list[str],
        history_keys: list[str],
        config: dict[str, Any],
    ) -> str:
        return self.rng.choice(legal_actions)


class ArkosBotAdapter(ExternalBot):
    """Wraps an ArkosEngine so two Arkos models (e.g. 1.9 Universal vs 1.8 Omni 3B) can play directly."""

    def __init__(self, engine: ArkosEngine, preset: str = "low", name: Optional[str] = None) -> None:
        self.engine = engine
        self.preset = preset
        self.name = name or f"{engine.model_name}({preset})"

    def select_action(
        self,
        *,
        game_id: str,
        seat: int,
        observation: dict[str, Any],
        legal_actions: list[str],
        history_keys: list[str],
        config: dict[str, Any],
    ) -> str:
        res = self.engine.act_from_history(
            game_id=game_id,
            seed=config["seed"],
            n_players=config["n_players"],
            ruleset=config["ruleset"],
            marine_draft=config["marine_draft"],
            peaceful=config["peaceful"],
            seat_maps=config["seat_maps"],
            promo_packs=config.get("promo_packs", ()),
            history_keys=history_keys,
            preset=self.preset,
        )
        return str(res["chosen_key"])


class StdioArkosBot(ExternalBot):
    """Runs any Arkos model in an isolated `--stdio` subprocess (enables Arkos 2.0 vs Arkos 1.9 Universal H2H)."""

    def __init__(
        self,
        model: str,
        *,
        preset: str = "low",
        device: str = "auto",
        threads: int = 4,
        models_dir: Optional[Path] = None,
        auto_download: bool = True,
        name: Optional[str] = None,
    ) -> None:
        self.model = str(model)
        self.preset = str(preset)
        self.name = name or f"{model}({preset})"
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "arkos_bot_api.server",
            "--stdio",
            "--model",
            self.model,
            "--preset",
            self.preset,
            "--device",
            str(device),
            "--threads",
            str(int(threads)),
        ]
        if models_dir is not None:
            cmd.extend(["--models-dir", str(models_dir)])
        if not auto_download:
            cmd.append("--no-download")
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        assert self._proc.stdout is not None
        ready_line = self._proc.stdout.readline()
        if not ready_line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"StdioArkosBot({self.model}) failed to start: {err}")
        ready = json.loads(ready_line)
        if not ready.get("ready"):
            raise RuntimeError(f"StdioArkosBot({self.model}) unexpected handshake: {ready}")

    def select_action(
        self,
        *,
        game_id: str,
        seat: int,
        observation: dict[str, Any],
        legal_actions: list[str],
        history_keys: list[str],
        config: dict[str, Any],
    ) -> str:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        req = {
            "op": "act_from_history",
            "game_id": game_id,
            "seed": config["seed"],
            "n_players": config["n_players"],
            "ruleset": config["ruleset"],
            "marine_draft": config["marine_draft"],
            "peaceful": config["peaceful"],
            "seat_maps": config["seat_maps"],
            "promo_packs": list(config.get("promo_packs", ())),
            "history_keys": history_keys,
            "preset": self.preset,
        }
        self._proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()
        resp_line = self._proc.stdout.readline()
        if not resp_line:
            raise RuntimeError(f"StdioArkosBot({self.model}) exited unexpectedly.")
        resp = json.loads(resp_line)
        if not resp.get("ok"):
            raise RuntimeError(f"StdioArkosBot({self.model}) error: {resp.get('error')}")
        return str(resp["chosen_key"])

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                assert self._proc.stdin is not None
                self._proc.stdin.write(json.dumps({"op": "quit"}) + "\n")
                self._proc.stdin.flush()
                self._proc.wait(timeout=10)
            except Exception:
                self._proc.kill()
        for s in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
            if s is not None:
                try:
                    s.close()
                except Exception:
                    pass


class HttpExternalBot(ExternalBot):
    """Calls any third-party HTTP bot endpoint (`POST /choose_action`) with zero-leak JSON state."""

    def __init__(self, url: str, name: str = "http-external-bot", timeout: float = 60.0) -> None:
        self.url = url
        self.name = name
        self.timeout = float(timeout)

    def select_action(
        self,
        *,
        game_id: str,
        seat: int,
        observation: dict[str, Any],
        legal_actions: list[str],
        history_keys: list[str],
        config: dict[str, Any],
    ) -> str:
        payload = json.dumps(
            {
                "game_id": game_id,
                "seat": seat,
                "config": config,
                "observation": observation,
                "legal_actions": legal_actions,
                "history_keys": history_keys,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        req = urllib.request.Request(
            self.url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if "action_key" in data and data["action_key"] is not None:
            return normalize_action_key(data["action_key"])
        if "action_idx" in data:
            return legal_actions[int(data["action_idx"])]
        raise ValueError(f"External HTTP bot returned neither action_key nor action_idx: {data}")


def _play_single_game(
    arbiter: ArkosEngine,
    seat_bots: Sequence[ExternalBot],
    *,
    seed: int,
    ruleset: str,
    marine_draft: bool,
    peaceful: bool,
    seat_maps: Sequence[str],
    promo_packs: Sequence[str],
    max_steps: int = 2500,
    game_id: str = "g0",
) -> dict[str, Any]:
    n_players = len(seat_bots)
    env = arbiter._make_env(
        seed=seed,
        n_players=n_players,
        ruleset=ruleset,
        marine_draft=marine_draft,
        peaceful=peaceful,
        seat_maps=seat_maps,
        promo_packs=promo_packs,
    )
    cfg = {
        "seed": int(seed),
        "n_players": n_players,
        "ruleset": str(ruleset),
        "marine_draft": bool(marine_draft),
        "peaceful": bool(peaceful),
        "seat_maps": list(seat_maps),
        "promo_packs": list(promo_packs),
    }
    history: list[str] = []
    truncated = False
    steps = 0
    while not env.is_over():
        if steps >= max_steps:
            truncated = True
            break
        actor = int(env.to_move())
        legal = [normalize_action_key(k) for k in env.legal_keys_json()]
        if len(legal) == 1:
            chosen = legal[0]
        else:
            bot = seat_bots[actor]
            if isinstance(bot, ArkosBotAdapter):
                obs = {}
            else:
                snap = json.loads(env.snapshot_json())
                obs = sanitize_observation(snap, viewer_seat=actor)
            chosen = normalize_action_key(
                bot.select_action(
                    game_id=f"{game_id}:s{actor}",
                    seat=actor,
                    observation=obs,
                    legal_actions=legal,
                    history_keys=history,
                    config=cfg,
                )
            )
            if chosen not in legal:
                raise ValueError(f"Bot '{bot.name}' chose illegal action {chosen} (num_legal={len(legal)})")
        env.step_by_key_json(chosen)
        history.append(chosen)
        steps += 1

    snap_end = json.loads(env.snapshot_json())
    scores = [int(x) for x in env.scores()] if env.is_over() else [int(x) for x in env.projected_final_vps()]
    turns = [int(p.get("turns_taken", 0)) for p in snap_end.get("players", [])]
    avg_t = sum(turns) / max(1, len(turns))
    return {
        "seed": seed,
        "seat_maps": list(seat_maps),
        "steps": steps,
        "truncated": truncated,
        "scores": scores,
        "turns": turns,
        "avg_turns": avg_t,
    }


def run_paired_match(
    arbiter: ArkosEngine,
    bot_a: ExternalBot,
    bot_b: ExternalBot,
    *,
    num_deals: int = 10,
    seed_base: int = 20261300,
    ruleset: str = "marine",
    marine_draft: bool = True,
    peaceful: bool = False,
    maps: Sequence[str] = ("map0",),
    promo_packs: Sequence[str] = (),
    max_steps: int = 2500,
) -> dict[str, Any]:
    """Run 2P paired mirror deals (A=seat0 vs B=seat1, then B=seat0 vs A=seat1 on identical seeds)."""
    t0 = time.time()
    a_wins = 0.0
    a_vps: list[float] = []
    b_vps: list[float] = []
    deal_dvps: list[float] = []
    all_turns: list[float] = []
    trunc_cnt = 0
    games_log: list[dict[str, Any]] = []

    for d in range(int(num_deals)):
        seed = int(seed_base) + d
        m_name = str(maps[d % len(maps)])
        seat_maps = (m_name, m_name)

        g1 = _play_single_game(
            arbiter,
            (bot_a, bot_b),
            seed=seed,
            ruleset=ruleset,
            marine_draft=marine_draft,
            peaceful=peaceful,
            seat_maps=seat_maps,
            promo_packs=promo_packs,
            max_steps=max_steps,
            game_id=f"d{d}_ab",
        )
        g2 = _play_single_game(
            arbiter,
            (bot_b, bot_a),
            seed=seed,
            ruleset=ruleset,
            marine_draft=marine_draft,
            peaceful=peaceful,
            seat_maps=seat_maps,
            promo_packs=promo_packs,
            max_steps=max_steps,
            game_id=f"d{d}_ba",
        )
        for g, a_seat, b_seat in ((g1, 0, 1), (g2, 1, 0)):
            if g["truncated"]:
                trunc_cnt += 1
            va, vb = float(g["scores"][a_seat]), float(g["scores"][b_seat])
            a_vps.append(va)
            b_vps.append(vb)
            all_turns.append(float(g["avg_turns"]))
            if va > vb:
                a_wins += 1.0
            elif va == vb:
                a_wins += 0.5
        deal_dvp = 0.5 * ((g1["scores"][0] - g1["scores"][1]) + (g2["scores"][1] - g2["scores"][0]))
        deal_dvps.append(float(deal_dvp))
        games_log.append({"deal": d, "seed": seed, "map": m_name, "ab": g1, "ba": g2, "paired_dvp": deal_dvp})

    n_games = 2 * int(num_deals)
    mean_dvp = sum(deal_dvps) / max(1, len(deal_dvps))
    if len(deal_dvps) > 1:
        var = sum((x - mean_dvp) ** 2 for x in deal_dvps) / (len(deal_dvps) - 1)
        se = math.sqrt(var / len(deal_dvps))
    else:
        se = 0.0
    mean_va = sum(a_vps) / max(1, len(a_vps))
    mean_vb = sum(b_vps) / max(1, len(b_vps))
    mean_t = sum(all_turns) / max(1, len(all_turns))
    ef_a = (mean_va + 114.0) / max(1.0, mean_t)
    ef_b = (mean_vb + 114.0) / max(1.0, mean_t)

    return {
        "bot_a": bot_a.name,
        "bot_b": bot_b.name,
        "deals": int(num_deals),
        "games": n_games,
        "truncated": trunc_cnt,
        "failed": 0,
        "wr_a_pct": round(100.0 * a_wins / max(1, n_games), 2),
        "dvp_a": round(mean_dvp, 2),
        "se_dvp": round(se, 2),
        "vp_a": round(mean_va, 2),
        "vp_b": round(mean_vb, 2),
        "avg_turns": round(mean_t, 2),
        "ef_a": round(ef_a, 4),
        "ef_b": round(ef_b, 4),
        "elapsed_s": round(time.time() - t0, 2),
        "details": games_log,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run paired 2P Ark Nova matches between Arkos 2.2 / Universal and an external bot.")
    ap.add_argument("--arkos-model", default="2.2", help="Arkos model alias or .pt path (default: 2.2)")
    ap.add_argument("--arkos-preset", default="low", help="Search preset for Bot A (low|medium|high|max|ultra)")
    ap.add_argument("--opp-arkos-model", default=None, help="Optional second Arkos model as Bot B (e.g. 2.2-universal or 2.0)")
    ap.add_argument("--opp-arkos-preset", default="low", help="Search preset for Bot B if using Arkos")
    ap.add_argument("--external-http", default=None, help="External HTTP Bot URL (POST /choose_action) as Bot B")
    ap.add_argument("--external-name", default="external-http-bot", help="Display name for external HTTP bot")
    ap.add_argument("--deals", type=int, default=5, help="Number of paired deals (2 games per deal)")
    ap.add_argument("--seed-base", type=int, default=20261300, help="Starting deal seed (default dev 20261300)")
    ap.add_argument("--ruleset", default="marine", choices=("base", "marine"))
    ap.add_argument("--no-draft", action="store_true", help="Disable Marine action drafting")
    ap.add_argument("--maps", default="map0,plana", help="Comma-separated map names")
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--models-dir", default=None)
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--rs-pkg", default=None)
    ap.add_argument("--rs-repo", default=None)
    ap.add_argument("--out", default=None, help="Optional JSON report output path")
    args = ap.parse_args()

    models_dir = Path(args.models_dir).expanduser().resolve() if args.models_dir else None
    eng_a = ArkosEngine(
        model=args.arkos_model,
        device=args.device,
        threads=args.threads,
        models_dir=models_dir,
        auto_download=(not args.no_download),
        rs_pkg_dir=args.rs_pkg,
        rs_repo_dir=args.rs_repo,
        default_preset=args.arkos_preset,
    )
    bot_a = ArkosBotAdapter(eng_a, preset=args.arkos_preset)

    stdio_b: StdioArkosBot | None = None
    try:
        if args.external_http:
            bot_b: ExternalBot = HttpExternalBot(args.external_http, name=args.external_name)
        elif args.opp_arkos_model:
            stdio_b = StdioArkosBot(
                args.opp_arkos_model,
                preset=args.opp_arkos_preset,
                device=args.device,
                threads=args.threads,
                models_dir=models_dir,
                auto_download=(not args.no_download),
            )
            bot_b = stdio_b
        else:
            bot_b = RandomLegalBot(seed=args.seed_base)

        map_list = [m.strip() for m in args.maps.split(",") if m.strip()]
        report = run_paired_match(
            eng_a,
            bot_a,
            bot_b,
            num_deals=args.deals,
            seed_base=args.seed_base,
            ruleset=args.ruleset,
            marine_draft=(args.ruleset == "marine" and not args.no_draft),
            maps=map_list,
        )
        summary = {k: v for k, v in report.items() if k != "details"}
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        if args.out:
            Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    finally:
        if stdio_b is not None:
            stdio_b.close()


if __name__ == "__main__":
    main()
