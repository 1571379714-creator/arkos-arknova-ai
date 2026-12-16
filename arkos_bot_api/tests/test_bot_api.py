"""End-to-end CPU integration tests for arkos_bot_api and portable web-18793 workers."""
from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib import request as urllib_request

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from arkos_bot_api.engine import ArkosEngine
from arkos_bot_api.examples.example_external_bot_server import BotHandler
from arkos_bot_api.match_runner import ArkosBotAdapter, HttpExternalBot, run_paired_match
from arkos_bot_api.models import default_models_dir, ensure_model, resolve_model_path, sha256_file
from arkos_bot_api.server import make_http_server


def _http_json(url: str, payload: dict | None = None, method: str | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib_request.Request(
        url,
        data=data,
        headers=headers,
        method=method or ("POST" if payload is not None else "GET"),
    )
    with urllib_request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


class ArkosBotApiIntegrationTest(unittest.TestCase):
    eng19: ArkosEngine
    eng18: ArkosEngine
    models_dir: Path

    @classmethod
    def setUpClass(cls) -> None:
        cls.models_dir = default_models_dir()
        cls.eng19 = ArkosEngine(
            "1.9-universal",
            device="cpu",
            threads=4,
            models_dir=cls.models_dir,
            auto_download=False,
            default_preset="low",
        )
        cls.eng18 = ArkosEngine(
            "1.8-omni-3b",
            device="cpu",
            threads=4,
            models_dir=cls.models_dir,
            auto_download=False,
            default_preset="low",
        )

    def test_01_registry_and_sha256(self) -> None:
        for alias in ("1.9-universal", "1.8-omni-3b"):
            target, spec = resolve_model_path(alias, models_dir=self.models_dir)
            self.assertIsNotNone(spec)
            assert spec is not None
            path = ensure_model(alias, models_dir=self.models_dir, auto_download=False)
            self.assertEqual(path.resolve(), target.resolve())
            self.assertTrue(path.is_file(), f"Missing {path}")
            self.assertTrue(sha256_file(path).lower().startswith(spec.sha256.lower()))

    def test_02_arkos19_2p_3p_4p_zero_leak_and_macro_search(self) -> None:
        for n_players, ruleset, draft, maps in (
            (2, "marine", True, ["map0", "plana"]),
            (3, "base", False, ["map0", "map1", "map2"]),
            (4, "marine", False, ["plan1a", "plan2a", "plan3a", "plan4a"]),
        ):
            created = self.eng19.create_session(
                seed=100 + n_players,
                n_players=n_players,
                ruleset=ruleset,
                marine_draft=draft,
                seat_maps=maps,
            )
            sid = created["session_id"]
            self.assertEqual(created["n_players"], n_players)
            self.assertFalse(created["is_over"])
            self.assertGreater(len(created["legal_actions"]), 0)

            obs = created["observation"]
            actor = created["actor"]
            # Strictly verify zero-leak sanitization
            self.assertNotIn("deck", obs)
            self.assertNotIn("final_deck", obs)
            self.assertEqual(len(obs["players"]), n_players)
            for idx, pl in enumerate(obs["players"]):
                if idx == actor:
                    self.assertIn("hand", pl)
                else:
                    self.assertNotIn("hand", pl)
                    self.assertNotIn("final_cards", pl)
                    self.assertNotIn("stored_cards", pl)
                    self.assertIn("hand_size", pl)
                    self.assertIn("final_cards_count", pl)
                    self.assertIn("stored_cards_count", pl)

            # Low preset (0-sim + zero-leak V_obs)
            act_low = self.eng19.choose_action(sid, preset="low")
            self.assertTrue(act_low["ok"])
            self.assertFalse(act_low["searched"])
            self.assertIn(act_low["chosen_key"], created["legal_actions"])

            # Medium preset (MacroSearch v4.3 / v4.3-MP) on 2P & 3P
            if n_players <= 3:
                act_med = self.eng19.choose_action(sid, preset="medium")
                self.assertTrue(act_med["ok"])
                self.assertIn(act_med["chosen_key"], created["legal_actions"])

            # Step & verify stateless act_from_history parity
            step_res = self.eng19.step(sid, act_low["chosen_key"])
            self.assertTrue(step_res["ok"])
            hist_res = self.eng19.act_from_history(
                seed=100 + n_players,
                n_players=n_players,
                ruleset=ruleset,
                marine_draft=draft,
                seat_maps=maps,
                history_keys=[act_low["chosen_key"]],
                preset="low",
            )
            self.assertTrue(hist_res["ok"])
            self.assertEqual(hist_res["actor"], step_res["actor"])
            self.assertIn(hist_res["chosen_key"], step_res["legal_actions"])
            self.assertTrue(self.eng19.delete_session(sid))

    def test_03_arkos18_2p_low_and_macro_search_on_shared_v43mp_so(self) -> None:
        self.assertEqual(self.eng18.max_seats, 2)
        self.assertTrue(self.eng18.has_obs_value)
        with self.assertRaises(ValueError):
            self.eng18.create_session(seed=7, n_players=3, ruleset="marine", marine_draft=False)

        created = self.eng18.create_session(
            seed=2026,
            n_players=2,
            ruleset="marine",
            marine_draft=True,
            seat_maps=["map0", "plana"],
        )
        sid = created["session_id"]
        act_low = self.eng18.choose_action(sid, preset="low")
        self.assertTrue(act_low["ok"])
        self.assertIn(act_low["chosen_key"], created["legal_actions"])

        act_med = self.eng18.choose_action(sid, preset="medium")
        self.assertTrue(act_med["ok"])
        self.assertIn(act_med["chosen_key"], created["legal_actions"])
        self.assertTrue(self.eng18.delete_session(sid))

    def test_04_http_server_and_stdio_protocol(self) -> None:
        server = make_http_server(self.eng19, host="127.0.0.1", port=0)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            base = f"http://127.0.0.1:{port}"
            health = _http_json(f"{base}/health")
            self.assertTrue(health["ok"])
            self.assertEqual(health["max_seats"], 4)

            created = _http_json(
                f"{base}/sessions",
                {"seed": 42, "n_players": 2, "ruleset": "marine", "marine_draft": True, "seat_maps": ["map0", "map0"]},
            )
            sid = created["session_id"]
            st = _http_json(f"{base}/sessions/{sid}")
            self.assertEqual(st["session_id"], sid)

            act = _http_json(f"{base}/sessions/{sid}/act", {"preset": "low"})
            self.assertTrue(act["ok"])
            self.assertIn(act["chosen_key"], created["legal_actions"])

            stepped = _http_json(f"{base}/sessions/{sid}/step", {"action_key": act["chosen_key"]})
            self.assertTrue(stepped["ok"])

            hist = _http_json(
                f"{base}/act_from_history",
                {
                    "seed": 42,
                    "n_players": 2,
                    "ruleset": "marine",
                    "marine_draft": True,
                    "seat_maps": ["map0", "map0"],
                    "history_keys": [act["chosen_key"]],
                    "preset": "low",
                },
            )
            self.assertTrue(hist["ok"])
            self.assertIn(hist["chosen_key"], stepped["legal_actions"])

            deleted = _http_json(f"{base}/sessions/{sid}", method="DELETE")
            self.assertTrue(deleted["ok"])
        finally:
            server.shutdown()
            server.server_close()

        # Verify --stdio UCI/GTP-style JSONL subprocess
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "arkos_bot_api.server",
                "--stdio",
                "--model",
                "1.9-universal",
                "--device",
                "cpu",
                "--threads",
                "2",
                "--models-dir",
                str(self.models_dir),
                "--no-download",
            ],
            cwd=str(REPO_ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            assert proc.stdin is not None and proc.stdout is not None
            ready = json.loads(proc.stdout.readline())
            self.assertTrue(ready["ready"])
            sid = ""
            for cmd in (
                {"op": "ping"},
                {"op": "create_session", "seed": 99, "n_players": 2, "ruleset": "marine", "marine_draft": True},
            ):
                proc.stdin.write(json.dumps(cmd) + "\n")
                proc.stdin.flush()
                resp = json.loads(proc.stdout.readline())
                self.assertTrue(resp["ok"])
                if cmd["op"] == "create_session":
                    sid = resp["session_id"]
            proc.stdin.write(json.dumps({"op": "act", "session_id": sid, "preset": "low"}) + "\n")
            proc.stdin.flush()
            act_resp = json.loads(proc.stdout.readline())
            self.assertTrue(act_resp["ok"])
            proc.stdin.write(json.dumps({"op": "quit"}) + "\n")
            proc.stdin.flush()
            quit_resp = json.loads(proc.stdout.readline())
            self.assertTrue(quit_resp["bye"])
            proc.wait(timeout=15)
            self.assertEqual(proc.returncode, 0)
        finally:
            if proc.poll() is None:
                proc.kill()
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass

    def test_05_paired_mirror_match_against_external_http_bot(self) -> None:
        ext_server = ThreadingHTTPServer(("127.0.0.1", 0), BotHandler)
        ext_port = ext_server.server_address[1]
        t = threading.Thread(target=ext_server.serve_forever, daemon=True)
        t.start()
        try:
            bot_a = ArkosBotAdapter(self.eng19, preset="low", name="Arkos-1.9-Low")
            bot_b = HttpExternalBot(
                f"http://127.0.0.1:{ext_port}/choose_action",
                name="ExampleHttpBot",
                timeout=10.0,
            )
            summary = run_paired_match(
                self.eng19,
                bot_a,
                bot_b,
                num_deals=1,
                seed_base=20261216,
                ruleset="marine",
                marine_draft=True,
                maps=("map0",),
            )
            self.assertEqual(summary["games"], 2)
            self.assertEqual(summary["failed"], 0)
            self.assertEqual(summary["truncated"], 0)
            self.assertGreater(summary["avg_turns"], 0.0)
            self.assertGreater(summary["ef_a"], 0.0)
            print(
                f"\n[paired_match] {summary['bot_a']} vs {summary['bot_b']}: "
                f"WR={summary['wr_a_pct']:.1f}%, "
                f"dVP={summary['dvp_a']:+.1f}, "
                f"A_VP={summary['vp_a']:.1f} (EF={summary['ef_a']:.4f}), "
                f"B_VP={summary['vp_b']:.1f} (EF={summary['ef_b']:.4f}), "
                f"T={summary['avg_turns']:.1f}, fail={summary['failed']}, trunc={summary['truncated']}"
            )
        finally:
            ext_server.shutdown()
            ext_server.server_close()

    def test_06_portable_web18793_native_workers(self) -> None:
        os.environ["ARKNOVA_NATIVE_WORKER"] = "1"
        os.environ["ARKNOVA_FORCE_DEVICE"] = "cpu"
        os.environ["ARKNOVA_ARKOS19_DIR"] = str(self.models_dir / "arkos-1.9")
        os.environ["ARKNOVA_ARKOS18_DIR"] = str(self.models_dir / "arkos-1.8")
        os.environ["ARKNOVA_ORACLE_ROOT"] = str(REPO_ROOT / "oracle" / "python-marine-draft")
        os.environ["ARKNOVA_RS_U19_V43_ROOT"] = str(self.eng19.rs_repo)
        os.environ["ARKNOVA_RS_U19_V43_PKG"] = str(self.eng19.rs_pkg)

        tools_dir = str(REPO_ROOT / "web-18793" / "runtime" / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        py_room_worker = importlib.import_module("py_room_worker")
        self.assertTrue(py_room_worker._use_native_worker())
        self.assertEqual(
            py_room_worker.RESEARCH_ROOT.resolve(),
            (REPO_ROOT / "oracle" / "python-marine-draft").resolve(),
        )

        u19_client = py_room_worker._make_u19_wsl_client(self.eng19.checkpoint_path, "cpu")
        gen4_client = py_room_worker._make_gen4_wsl_client(self.eng18.checkpoint_path, "cpu")
        try:
            r19 = u19_client.ask({"op": "ping"})
            self.assertTrue(r19["ok"])
            self.assertEqual(r19["device"], "cpu")
            r18 = gen4_client.ask({"op": "ping"})
            self.assertTrue(r18["ok"])
            self.assertEqual(r18["device"], "cpu")
        finally:
            u19_client.close()
            gen4_client.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
