"""HTTP JSON & stdio JSON-Lines (UCI/GTP-style) server for Arkos 2.2 (1.80B / Universal 600M) & legacy models.

Examples:
  # HTTP API server (default 127.0.0.1:18800, Arkos 2.2 1.80B + MacroSearch v10)
  python -m arkos_bot_api.server --model 2.2 --preset high --port 18800

  # UCI/GTP-style stdio JSON-Lines process (language-agnostic, 2P-4P Universal 600M + v10/v10-MP)
  python -m arkos_bot_api.server --stdio --model 2.2-universal --preset high
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from typing import Any
from urllib.parse import parse_qs, urlparse

from .engine import ArkosEngine


def _dispatch_op(engine: ArkosEngine, req: dict[str, Any]) -> dict[str, Any]:
    op = str(req.get("op") or "").strip().lower()
    if op in ("ping", "health", "info"):
        return engine.info()
    if op == "create_session":
        return engine.create_session(
            session_id=req.get("session_id"),
            seed=int(req.get("seed", 20261216)),
            n_players=int(req.get("n_players", 2)),
            ruleset=str(req.get("ruleset", "marine")),
            marine_draft=bool(req.get("marine_draft", True)),
            peaceful=bool(req.get("peaceful", False)),
            seat_maps=req.get("seat_maps") or ("map0", "map0"),
            promo_packs=req.get("promo_packs") or (),
        )
    if op == "get_state":
        return engine.get_state(
            str(req["session_id"]),
            viewer_seat=req.get("viewer_seat"),
            include_snapshot=bool(req.get("include_snapshot", True)),
        )
    if op == "step":
        return engine.step(
            str(req["session_id"]),
            req["action_key"],
            include_snapshot=bool(req.get("include_snapshot", False)),
        )
    if op in ("act", "choose_action"):
        return engine.choose_action(
            str(req["session_id"]),
            preset=req.get("preset"),
            det_seed=req.get("det_seed"),
            apply=bool(req.get("apply", False)),
            top_k=int(req.get("top_k", 5)),
        )
    if op == "delete_session":
        ok = engine.delete_session(str(req["session_id"]))
        return {"ok": ok, "deleted": ok}
    if op == "act_from_history":
        return engine.act_from_history(
            game_id=str(req.get("game_id", "default")),
            seed=int(req.get("seed", 20261216)),
            n_players=int(req.get("n_players", 2)),
            ruleset=str(req.get("ruleset", "marine")),
            marine_draft=bool(req.get("marine_draft", True)),
            peaceful=bool(req.get("peaceful", False)),
            seat_maps=req.get("seat_maps") or ("map0", "map0"),
            promo_packs=req.get("promo_packs") or (),
            history_keys=req.get("history_keys") or (),
            preset=req.get("preset"),
            det_seed=req.get("det_seed"),
            top_k=int(req.get("top_k", 5)),
        )
    raise ValueError(f"Unsupported op: {op}")


def run_stdio_loop(engine: ArkosEngine) -> None:
    ready = engine.info()
    ready["ready"] = True
    sys.stdout.write(json.dumps(ready, ensure_ascii=False) + "\n")
    sys.stdout.flush()
    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
            if str(req.get("op") or "").strip().lower() in ("quit", "exit"):
                sys.stdout.write(json.dumps({"ok": True, "bye": True}) + "\n")
                sys.stdout.flush()
                break
            resp = _dispatch_op(engine, req)
        except Exception as exc:
            resp = {"ok": False, "error": str(exc)}
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()


def make_http_server(engine: ArkosEngine, host: str = "127.0.0.1", port: int = 18800) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[arkos-api] {self.address_string()} - {fmt % args}\n")

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0:
                return {}
            raw = self.rfile.read(n).decode("utf-8")
            return json.loads(raw) if raw.strip() else {}

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            qs = parse_qs(parsed.query)
            try:
                if path in ("/", "/health", "/info"):
                    self._send_json(200, engine.info())
                    return
                parts = [p for p in path.split("/") if p]
                if len(parts) == 2 and parts[0] == "sessions":
                    vs = int(qs["viewer_seat"][0]) if "viewer_seat" in qs else None
                    inc = qs.get("include_snapshot", ["1"])[0].lower() not in ("0", "false")
                    self._send_json(200, engine.get_state(parts[1], viewer_seat=vs, include_snapshot=inc))
                    return
                self._send_json(404, {"ok": False, "error": f"Not found: {path}"})
            except KeyError as exc:
                self._send_json(404, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})

        def do_DELETE(self) -> None:
            parsed = urlparse(self.path)
            parts = [p for p in parsed.path.split("/") if p]
            if len(parts) == 2 and parts[0] == "sessions":
                ok = engine.delete_session(parts[1])
                self._send_json(200 if ok else 404, {"ok": ok, "deleted": ok})
                return
            self._send_json(404, {"ok": False, "error": f"Not found: {parsed.path}"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/")
            parts = [p for p in path.split("/") if p]
            try:
                body = self._read_json()
                if path == "/sessions":
                    self._send_json(
                        201,
                        engine.create_session(
                            session_id=body.get("session_id"),
                            seed=int(body.get("seed", 20261216)),
                            n_players=int(body.get("n_players", 2)),
                            ruleset=str(body.get("ruleset", "marine")),
                            marine_draft=bool(body.get("marine_draft", True)),
                            peaceful=bool(body.get("peaceful", False)),
                            seat_maps=body.get("seat_maps") or ("map0", "map0"),
                            promo_packs=body.get("promo_packs") or (),
                        ),
                    )
                    return
                if len(parts) == 3 and parts[0] == "sessions" and parts[2] == "step":
                    self._send_json(
                        200,
                        engine.step(
                            parts[1],
                            body["action_key"],
                            include_snapshot=bool(body.get("include_snapshot", False)),
                        ),
                    )
                    return
                if len(parts) == 3 and parts[0] == "sessions" and parts[2] in ("act", "choose_action"):
                    self._send_json(
                        200,
                        engine.choose_action(
                            parts[1],
                            preset=body.get("preset"),
                            det_seed=body.get("det_seed"),
                            apply=bool(body.get("apply", False)),
                            top_k=int(body.get("top_k", 5)),
                        ),
                    )
                    return
                if path == "/act_from_history":
                    self._send_json(
                        200,
                        engine.act_from_history(
                            game_id=str(body.get("game_id", "default")),
                            seed=int(body.get("seed", 20261216)),
                            n_players=int(body.get("n_players", 2)),
                            ruleset=str(body.get("ruleset", "marine")),
                            marine_draft=bool(body.get("marine_draft", True)),
                            peaceful=bool(body.get("peaceful", False)),
                            seat_maps=body.get("seat_maps") or ("map0", "map0"),
                            promo_packs=body.get("promo_packs") or (),
                            history_keys=body.get("history_keys") or (),
                            preset=body.get("preset"),
                            det_seed=body.get("det_seed"),
                            top_k=int(body.get("top_k", 5)),
                        ),
                    )
                    return
                if path == "/rpc":
                    self._send_json(200, _dispatch_op(engine, body))
                    return
                self._send_json(404, {"ok": False, "error": f"Not found: {path}"})
            except KeyError as exc:
                self._send_json(404, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})

    return ThreadingHTTPServer((host, int(port)), Handler)


def main() -> None:
    ap = argparse.ArgumentParser(description="Arkos 2.2 (1.80B / Universal 600M) Bot API Server (HTTP or stdio UCI)")
    ap.add_argument(
        "--model",
        default="2.2",
        help="Model alias or .pt path (default: 2.2; use 2.2-universal for 3P/4P/Base/Non-Draft/Peaceful)",
    )
    ap.add_argument("--preset", default="high", help="Default search preset: low | medium | high | max | ultra")
    ap.add_argument("--device", default="auto", help="Device: auto | cuda | cpu")
    ap.add_argument("--threads", type=int, default=4, help="CPU / search worker threads")
    ap.add_argument("--models-dir", default=None, help="Directory for cached model weights")
    ap.add_argument("--no-download", action="store_true", help="Disable auto-download from GitHub Releases")
    ap.add_argument("--rs-pkg", default=None, help="Directory containing compiled arknova_rs extension")
    ap.add_argument("--rs-repo", default=None, help="Directory containing python/ppo/model_ppo.py")
    ap.add_argument("--stdio", action="store_true", help="Run in UCI/GTP-style stdin/stdout JSONL mode")
    ap.add_argument("--host", default="127.0.0.1", help="HTTP bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=18800, help="HTTP bind port (default: 18800)")
    args = ap.parse_args()

    engine = ArkosEngine(
        model=args.model,
        device=args.device,
        threads=args.threads,
        models_dir=Path(args.models_dir) if args.models_dir else None,
        auto_download=(not args.no_download),
        rs_pkg_dir=args.rs_pkg,
        rs_repo_dir=args.rs_repo,
        default_preset=args.preset,
    )
    if args.stdio:
        run_stdio_loop(engine)
        return

    srv = make_http_server(engine, host=args.host, port=args.port)
    info = engine.info()
    sys.stderr.write(
        f"[arkos-api] Ready on http://{args.host}:{args.port} | model={info['model']} ({info['checkpoint']}) "
        f"| device={info['device']} | max_seats={info['max_seats']} | preset={info['default_preset']}\n"
    )
    sys.stderr.flush()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
