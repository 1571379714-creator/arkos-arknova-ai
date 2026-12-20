"""End-to-end CPU integration tests for Arkos 2.0 (4.5B + BeliefNet V1), Arkos 1.9 Universal,
arkos_bot_api, and portable native web-18793 workers.
"""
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
from arkos_bot_api.match_runner import ArkosBotAdapter, HttpExternalBot, StdioArkosBot, run_paired_match
from arkos_bot_api.models import MODEL_REGISTRY, default_models_dir, ensure_model, resolve_model_path, sha256_file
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
    with urllib_request.urlopen(req, timeout=90) as resp:
        return json.loads(resp.read().decode("utf-8"))


class ArkosV20IntegrationTest(unittest.TestCase):
    eng20: ArkosEngine
    models_dir: Path

    @classmethod
    def setUpClass(cls) -> None:
        cls.models_dir = default_models_dir()
        cls.eng20 = ArkosEngine(
            "2.0",
            device="cpu",
            threads=4,
            models_dir=cls.models_dir,
            auto_download=False,
            default_preset="low",
        )

    def test_01_registry_and_sha256(self) -> None:
        self.assertIn("2.0-4.5b", MODEL_REGISTRY)
        self.assertIn("2.0-4.5b-vobs", MODEL_REGISTRY)
        self.assertIn("1.9-universal", MODEL_REGISTRY)
        for k in MODEL_REGISTRY:
            self.assertFalse(k.startswith("1.8"), f"Legacy 1.8 key still present: {k}")

        for alias in ("2.0", "1.9-universal"):
            target, spec = resolve_model_path(alias, models_dir=self.models_dir)
            self.assertIsNotNone(spec)
            assert spec is not None
            path = ensure_model(alias, models_dir=self.models_dir, auto_download=False)
            self.assertEqual(path.resolve(), target.resolve())
            self.assertTrue(path.is_file(), f"Missing {path}")
            self.assertTrue(sha256_file(path).lower().startswith(spec.sha256.lower()))

    def test_02_arkos20_low_macro_belief_and_zero_leak(self) -> None:
        info = self.eng20.info()
        self.assertEqual(info["engine_family"], "v20")
        self.assertEqual(info["max_seats"], 2)
        self.assertTrue(info["has_obs_value"])
        self.assertTrue(info["has_learned_belief"])

        # Reject 3P / Base cleanly pointing to 1.9-universal
        with self.assertRaises(ValueError):
            self.eng20.create_session(seed=7, n_players=3, ruleset="marine", marine_draft=True)
        with self.assertRaises(ValueError):
            self.eng20.create_session(seed=7, n_players=2, ruleset="base", marine_draft=False)

        for maps in (["map0", "plana"], ["plan13", "plan14"]):
            created = self.eng20.create_session(
                seed=20261221,
                n_players=2,
                ruleset="marine",
                marine_draft=True,
                seat_maps=maps,
            )
            sid = created["session_id"]
            self.assertFalse(created["is_over"])
            self.assertGreater(len(created["legal_actions"]), 0)

            obs = created["observation"]
            actor = created["actor"]
            self.assertNotIn("deck", obs)
            self.assertNotIn("final_deck", obs)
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

            act_low = self.eng20.choose_action(sid, preset="low")
            self.assertTrue(act_low["ok"])
            self.assertFalse(act_low["searched"])
            self.assertIn(act_low["chosen_key"], created["legal_actions"])

            # Medium preset (MacroSearch v4.3-Light + Learned BeliefNet V1 T=0.80)
            act_med = self.eng20.choose_action(sid, preset="medium")
            self.assertTrue(act_med["ok"])
            self.assertIn(act_med["chosen_key"], created["legal_actions"])

            step_res = self.eng20.step(sid, act_low["chosen_key"])
            self.assertTrue(step_res["ok"])
            hist_res = self.eng20.act_from_history(
                seed=20261221,
                n_players=2,
                ruleset="marine",
                marine_draft=True,
                seat_maps=maps,
                history_keys=[act_low["chosen_key"]],
                preset="low",
            )
            self.assertTrue(hist_res["ok"])
            self.assertEqual(hist_res["actor"], step_res["actor"])
            self.assertIn(hist_res["chosen_key"], step_res["legal_actions"])
            self.assertTrue(self.eng20.delete_session(sid))

    def test_03_arkos20_http_and_stdio_protocol(self) -> None:
        server = make_http_server(self.eng20, host="127.0.0.1", port=0)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            base = f"http://127.0.0.1:{port}"
            health = _http_json(f"{base}/health")
            self.assertTrue(health["ok"])
            self.assertEqual(health["engine_family"], "v20")
            self.assertTrue(health["has_learned_belief"])

            created = _http_json(
                f"{base}/sessions",
                {"seed": 42, "n_players": 2, "ruleset": "marine", "marine_draft": True, "seat_maps": ["map0", "plan13"]},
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
                    "seat_maps": ["map0", "plan13"],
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

        # Verify --stdio JSONL subprocess for Arkos 2.0
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "arkos_bot_api.server",
                "--stdio",
                "--model",
                "2.0",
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
            self.assertEqual(ready["engine_family"], "v20")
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

    def test_04_paired_match_arkos20_vs_external_http_bot(self) -> None:
        ext_server = ThreadingHTTPServer(("127.0.0.1", 0), BotHandler)
        ext_port = ext_server.server_address[1]
        t = threading.Thread(target=ext_server.serve_forever, daemon=True)
        t.start()
        try:
            bot_a = ArkosBotAdapter(self.eng20, preset="low", name="Arkos-2.0-4.5B-Low")
            bot_b = HttpExternalBot(
                f"http://127.0.0.1:{ext_port}/choose_action",
                name="ExampleHttpBot",
                timeout=10.0,
            )
            summary = run_paired_match(
                self.eng20,
                bot_a,
                bot_b,
                num_deals=1,
                seed_base=20261300,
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
                f"\n[paired_match_http] {summary['bot_a']} vs {summary['bot_b']}: "
                f"WR={summary['wr_a_pct']:.1f}%, dVP={summary['dvp_a']:+.1f}, "
                f"A_VP={summary['vp_a']:.1f} (EF={summary['ef_a']:.4f}), "
                f"B_VP={summary['vp_b']:.1f} (EF={summary['ef_b']:.4f}), "
                f"T={summary['avg_turns']:.1f}, fail={summary['failed']}, trunc={summary['truncated']}"
            )
        finally:
            ext_server.shutdown()
            ext_server.server_close()

    def test_05_cross_family_match_arkos20_vs_arkos19_via_stdio(self) -> None:
        bot_a = ArkosBotAdapter(self.eng20, preset="low", name="Arkos-2.0-4.5B-Low")
        bot_b = StdioArkosBot(
            "1.9-universal",
            preset="low",
            device="cpu",
            threads=2,
            models_dir=self.models_dir,
            auto_download=False,
            name="Arkos-1.9-Universal-Low",
        )
        try:
            summary = run_paired_match(
                self.eng20,
                bot_a,
                bot_b,
                num_deals=1,
                seed_base=20261301,
                ruleset="marine",
                marine_draft=True,
                maps=("plan13",),
            )
            self.assertEqual(summary["games"], 2)
            self.assertEqual(summary["failed"], 0)
            self.assertEqual(summary["truncated"], 0)
            print(
                f"\n[paired_match_20_vs_19] {summary['bot_a']} vs {summary['bot_b']}: "
                f"WR={summary['wr_a_pct']:.1f}%, dVP={summary['dvp_a']:+.1f}, "
                f"A_VP={summary['vp_a']:.1f} (EF={summary['ef_a']:.4f}), "
                f"B_VP={summary['vp_b']:.1f} (EF={summary['ef_b']:.4f}), "
                f"T={summary['avg_turns']:.1f}, fail={summary['failed']}, trunc={summary['truncated']}"
            )
        finally:
            bot_b.close()

    def test_06_arkos19_universal_2p_3p_4p_via_stdio(self) -> None:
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
            self.assertEqual(ready["engine_family"], "v19")
            self.assertEqual(ready["max_seats"], 4)

            for n_p, ruleset, draft, maps in (
                (3, "base", False, ["map0", "map1", "map2"]),
                (4, "marine", False, ["plan1a", "plan2a", "plan3a", "plan4a"]),
            ):
                proc.stdin.write(
                    json.dumps(
                        {
                            "op": "create_session",
                            "seed": 300 + n_p,
                            "n_players": n_p,
                            "ruleset": ruleset,
                            "marine_draft": draft,
                            "seat_maps": maps,
                        }
                    )
                    + "\n"
                )
                proc.stdin.flush()
                cr = json.loads(proc.stdout.readline())
                self.assertTrue(cr["ok"])
                self.assertEqual(cr["n_players"], n_p)
                self.assertNotIn("deck", cr["observation"])
                sid = cr["session_id"]

                proc.stdin.write(json.dumps({"op": "act", "session_id": sid, "preset": "medium" if n_p == 3 else "low"}) + "\n")
                proc.stdin.flush()
                ar = json.loads(proc.stdout.readline())
                self.assertTrue(ar["ok"])
                self.assertIn(ar["chosen_key"], cr["legal_actions"])

                proc.stdin.write(json.dumps({"op": "delete_session", "session_id": sid}) + "\n")
                proc.stdin.flush()
                self.assertTrue(json.loads(proc.stdout.readline())["ok"])

            proc.stdin.write(json.dumps({"op": "quit"}) + "\n")
            proc.stdin.flush()
            self.assertTrue(json.loads(proc.stdout.readline())["bye"])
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

    def test_07_portable_web18793_native_arkos20_and_arkos19_workers(self) -> None:
        os.environ["ARKNOVA_NATIVE_WORKER"] = "1"
        os.environ["ARKNOVA_FORCE_DEVICE"] = "cpu"
        os.environ["ARKNOVA_ARKOS20_DIR"] = str(self.models_dir / "arkos-2.0")
        os.environ["ARKNOVA_ARKOS20_CKPT"] = str(self.eng20.checkpoint_path)
        os.environ["ARKNOVA_ARKOS19_DIR"] = str(self.models_dir / "arkos-1.9")
        os.environ["ARKNOVA_ORACLE_ROOT"] = str(REPO_ROOT / "oracle" / "python-marine-draft")
        os.environ["ARKNOVA_RS_V20_ROOT"] = str(self.eng20.rs_repo)
        os.environ["ARKNOVA_RS_V20_PKG"] = str(self.eng20.rs_pkg)

        tools_dir = str(REPO_ROOT / "web-18793" / "runtime" / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        py_room_worker = importlib.import_module("py_room_worker")
        self.assertTrue(py_room_worker._use_native_worker())

        a20_client = py_room_worker._make_arkos20_wsl_client("cpu")
        u19_ckpt, _ = resolve_model_path("1.9-universal", models_dir=self.models_dir)
        u19_client = py_room_worker._make_u19_wsl_client(u19_ckpt, "cpu")
        try:
            r20 = a20_client.ask({"op": "ping"})
            self.assertTrue(r20["ok"])
            self.assertEqual(r20["device"], "cpu")
            self.assertEqual(r20["model"], "arkos-2.0-4.5b-multihead")
            self.assertTrue(r20["hasVObs"])
            self.assertTrue(r20["hasLearnedBelief"])

            r19 = u19_client.ask({"op": "ping"})
            self.assertTrue(r19["ok"])
            self.assertEqual(r19["device"], "cpu")
        finally:
            a20_client.close()
            u19_client.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
