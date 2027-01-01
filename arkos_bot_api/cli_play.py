"""Zero-Go / Zero-Node interactive terminal play against Arkos 2.2 (1.80B / Universal 600M) & legacy models."""
from __future__ import annotations

import argparse
import json
from typing import Any

from .engine import ArkosEngine


def _fmt_player(p: dict[str, Any]) -> str:
    return (
        f"P{p['idx']} | VP={p.get('victory_points', 0):+3d} "
        f"AP={p.get('appeal', 0):2d} CP={p.get('conservation', 0):2d} "
        f"Rep={p.get('reputation', 0):2d} $={p.get('money', 0):2d} "
        f"X={p.get('xtokens', 0)} T={p.get('turns_taken', 0)}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Play Ark Nova in the terminal against Arkos 2.2 (1.80B / Universal 600M).")
    ap.add_argument(
        "--model",
        default="2.2",
        help="2.2 (2P Marine Draft 25 maps) | 2.2-universal (2P-4P all modes) | 2.0 | 1.9-universal | path/to.pt",
    )
    ap.add_argument("--preset", default="high", help="low (0-sim) | medium | high | max | ultra")
    ap.add_argument("--players", type=int, default=2, choices=(2, 3, 4))
    ap.add_argument("--ruleset", default="marine", choices=("base", "marine"))
    ap.add_argument("--no-draft", action="store_true")
    ap.add_argument("--maps", default="map0", help="Comma-separated maps per seat (e.g. map0,plana)")
    ap.add_argument("--human-seat", type=int, default=0, help="Human seat index (set -1 for AI vs AI watch mode)")
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--rs-pkg", default=None)
    ap.add_argument("--rs-repo", default=None)
    args = ap.parse_args()

    maps = [m.strip() for m in args.maps.split(",") if m.strip()]
    if len(maps) == 1:
        maps = maps * args.players
    engine = ArkosEngine(
        model=args.model,
        device=args.device,
        threads=args.threads,
        rs_pkg_dir=args.rs_pkg,
        rs_repo_dir=args.rs_repo,
        default_preset=args.preset,
    )
    info = engine.info()
    print(f"Loaded {info['model']} ({info['checkpoint']}) on {info['device']} | preset={args.preset}")
    st = engine.create_session(
        seed=args.seed,
        n_players=args.players,
        ruleset=args.ruleset,
        marine_draft=(args.ruleset == "marine" and not args.no_draft),
        seat_maps=maps,
    )
    sid = st["session_id"]

    while not st["is_over"]:
        actor = st["actor"]
        legal = st["legal_actions"]
        obs = st.get("observation") or {}
        if len(legal) == 1:
            st = engine.step(sid, legal[0], include_snapshot=True)
            continue

        if actor != args.human_seat:
            res = engine.choose_action(sid, preset=args.preset, apply=True, top_k=3)
            print(
                f"[Arkos P{actor}] frame={res['frame']} val={res['val']:+.3f} "
                f"searched={res['searched']} -> {res['chosen_key']}"
            )
            st = engine.get_state(sid, include_snapshot=True)
            continue

        print("\n" + "=" * 72)
        for pl in obs.get("players", []):
            print("  " + _fmt_player(pl))
        print(f"  Display: {obs.get('display')} | Break={obs.get('break_pos')}")
        print(f"  Your turn (P{actor}) | frame={st['frame']} | {len(legal)} legal actions:")
        show_n = min(len(legal), 30)
        for i in range(show_n):
            print(f"    [{i:2d}] {legal[i]}")
        if len(legal) > show_n:
            print(f"    ... ({len(legal) - show_n} more; type 'all' to list all, 'hint' for Arkos advice, 'q' to quit)")

        while True:
            raw = input("Enter index / 'hint' / 'all' / 'q': ").strip()
            if raw.lower() in ("q", "quit", "exit"):
                return
            if raw.lower() == "all":
                for i, k in enumerate(legal):
                    print(f"    [{i:2d}] {k}")
                continue
            if raw.lower() == "hint":
                hint = engine.choose_action(sid, preset=args.preset, apply=False, top_k=5)
                print(f"  [Arkos Hint] val={hint['val']:+.3f} (searched={hint['searched']})")
                for c in hint["top_candidates"]:
                    print(f"    idx={c['idx']:2d} p={c['prob']:.3f}  {c['key']}")
                continue
            try:
                idx = int(raw)
                if 0 <= idx < len(legal):
                    st = engine.step(sid, legal[idx], include_snapshot=True)
                    break
            except ValueError:
                pass
            print("Invalid input. Enter a number in range, 'hint', 'all', or 'q'.")

    print("\n=== GAME OVER ===")
    print("Scores:", st.get("scores"), "Winners:", st.get("winners"))


if __name__ == "__main__":
    main()
