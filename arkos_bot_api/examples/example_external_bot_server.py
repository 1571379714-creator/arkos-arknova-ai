"""Minimal template showing how ANY third-party Ark Nova AI (e.g. collinfeng/ark-nova-ai)
can expose a single HTTP endpoint (`POST /choose_action`) to play paired mirror matches
against Arkos 2.0 (4.5B + BeliefNet V1) or Arkos 1.9 Universal via `python -m arkos_bot_api.match_runner`.

Run this example server:
  python arkos_bot_api/examples/example_external_bot_server.py --port 9000

Then pit it against Arkos 2.0 4.5B (paired mirror deals):
  python -m arkos_bot_api.match_runner \
    --arkos-model 2.0 --arkos-preset high \
    --external-http http://127.0.0.1:9000/choose_action \
    --external-name my-custom-ai --deals 10 --maps map0,plana
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any


def choose_my_action(
    *,
    game_id: str,
    seat: int,
    config: dict[str, Any],
    observation: dict[str, Any],
    legal_actions: list[str],
    history_keys: list[str],
) -> str:
    """Replace this function with your own engine / neural network policy!

    Parameters received on every decision:
    - `observation`: Strictly zero-leak public + own-hand JSON snapshot
      (contains `players`, `display`, `base_projects`, `projects`, `break_pos`,
       `bonus_tiles`, `partner_zoos_available`, `universities_available`,
       your seat's `hand` & `final_cards`, and only counts for opponents' hidden cards).
    - `legal_actions`: List of canonical semantic JSON strings, e.g.:
        '["draft","build_1"]'
        '["turn","animals",{"slot":5,...}]'
        '["build","enclosure_2",...]'
    - `history_keys`: Complete sequence of semantic actions played so far from seed `config["seed"]`.

    Return either any string from `legal_actions` (as `action_key`) or its integer index (`action_idx`).
    """
    # Example placeholder: deterministically pick the first legal action.
    return legal_actions[0]


class BotHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def do_POST(self) -> None:
        if self.path.rstrip("/") != "/choose_action":
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length") or 0)
        req = json.loads(self.rfile.read(length).decode("utf-8"))
        chosen = choose_my_action(
            game_id=req["game_id"],
            seat=int(req["seat"]),
            config=req["config"],
            observation=req["observation"],
            legal_actions=req["legal_actions"],
            history_keys=req["history_keys"],
        )
        body = json.dumps({"action_key": chosen}, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9000)
    args = ap.parse_args()

    srv = ThreadingHTTPServer((args.host, args.port), BotHandler)
    print(f"[example-external-bot] Listening on http://{args.host}:{args.port}/choose_action")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
