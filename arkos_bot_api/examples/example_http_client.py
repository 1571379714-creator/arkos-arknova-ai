"""Minimal client calling the Arkos HTTP Bot API server (`python -m arkos_bot_api.server`)."""
from __future__ import annotations

import json
import urllib.request

BASE = "http://127.0.0.1:18800"


def post(path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> None:
    st = post(
        "/sessions",
        {
            "seed": 20261216,
            "n_players": 2,
            "ruleset": "marine",
            "marine_draft": True,
            "seat_maps": ["map0", "plana"],
        },
    )
    sid = st["session_id"]
    print("Created session:", sid, "actor:", st["actor"], "legal:", st["legal_actions"][:3])

    # Ask Arkos to pick and apply the first move
    act = post(f"/sessions/{sid}/act", {"preset": "medium", "apply": True})
    print("Arkos move:", act["chosen_key"], "val:", act["val"], "searched:", act["searched"])

    # Or query statelessly from action history
    hist_act = post(
        "/act_from_history",
        {
            "game_id": "demo",
            "seed": 20261216,
            "n_players": 2,
            "ruleset": "marine",
            "marine_draft": True,
            "seat_maps": ["map0", "plana"],
            "history_keys": [act["chosen_key"]],
            "preset": "low",
        },
    )
    print("Next move via /act_from_history:", hist_act["chosen_key"], "val:", hist_act["val"])


if __name__ == "__main__":
    main()
