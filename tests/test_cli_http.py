"""End-to-end tests for CLI commands, HTTP direct dispatch, and real-port HTTP server."""

from __future__ import annotations

import io
import json
import threading
import unittest
import urllib.request
from contextlib import redirect_stdout

from ge_czochralski.cli import main as cli_main
from ge_czochralski.http_api import PullerApiApplication, create_http_server
from ge_czochralski.ingot_ledger import RuleVersionRecord


class TestCliAndHttp(unittest.TestCase):
    def test_cli_demo_outputs_aligned_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["demo"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["mode"], "demo")
        self.assertEqual(data["quarantine_count"], 1)
        self.assertTrue(data["reconciliation"]["aligned"])

    def test_cli_bench_outputs_throughput_and_peak_memory(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["bench", "--items", "256", "--batch-size", "32"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["mode"], "bench")
        self.assertEqual(data["items"], 256)
        self.assertGreater(data["throughput_items_per_sec"], 0.0)
        self.assertGreater(data["peak_memory_kb"], 0.0)

    def test_cli_fault_replay_verifies_five_modes_and_rollback(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["fault-replay"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["five_mode_equivalence"]["all_digests_equal"])
        self.assertTrue(data["stale_version_blocked"])
        self.assertTrue(data["retraction_restored_clean"])

    def test_http_direct_dispatch_full_business_flow(self) -> None:
        app = PullerApiApplication(":memory:")
        try:
            st_h, body_h = app.dispatch("GET", "/healthz")
            self.assertEqual(st_h, 200)
            self.assertEqual(body_h["status"], "ok")

            st_r, body_r = app.dispatch("GET", "/routes")
            self.assertEqual(st_r, 200)
            self.assertGreaterEqual(len(body_r["routes"]), 6)

            samples = [
                s.to_dict()
                for s in app.audit.generate_synthetic_puller_run("GE-API-01", 12, start_epoch=100.0)
            ]
            st_b, body_b = app.dispatch(
                "POST",
                "/api/ingots/batches",
                {
                    "batch_id": "api-b-1",
                    "ingot_id": "GE-API-01",
                    "window_start": 100.0,
                    "window_end": 200.0,
                    "batch_size": 4,
                    "samples": samples,
                },
            )
            self.assertEqual(st_b, 200)
            self.assertTrue(body_b["committed"])

            st_c, body_c = app.dispatch("GET", "/api/ingots/checkpoints?ingot_id=GE-API-01")
            self.assertEqual(st_c, 200)
            self.assertEqual(body_c["checkpoint"]["valid_samples"], 12)

            st_rec, body_rec = app.dispatch(
                "POST",
                "/api/ingots/reconcile",
                {
                    "ingot_id": "GE-API-01",
                    "window_start": 100.0,
                    "window_end": 200.0,
                    "samples": samples,
                },
            )
            self.assertEqual(st_rec, 200)
            self.assertTrue(body_rec["five_mode_replay"]["all_digests_equal"])
            self.assertTrue(body_rec["reconciliation"]["aligned"])
        finally:
            app.close()

    def test_http_rollback_and_stale_version_conflict(self) -> None:
        app = PullerApiApplication(":memory:")
        try:
            app.ledger.register_rule_version(
                RuleVersionRecord("rv-2", "active", 12.5, 3.2, 1225.0, 0.8, 4.0, 3.5),
                activate=True,
            )
            st_rb, body_rb = app.dispatch(
                "POST",
                "/api/ingots/versions/rollback",
                {"target_version": "rv-1", "reason": "api_test_rollback"},
            )
            self.assertEqual(st_rb, 200)
            self.assertEqual(body_rb["active_version"], "rv-1")

            samples = [
                s.to_dict()
                for s in app.audit.generate_synthetic_puller_run("GE-API-02", 4, start_epoch=100.0)
            ]
            st_stale, body_stale = app.dispatch(
                "POST",
                "/api/ingots/batches",
                {
                    "batch_id": "api-stale-1",
                    "ingot_id": "GE-API-02",
                    "rule_version": "rv-2",
                    "window_start": 100.0,
                    "window_end": 200.0,
                    "samples": samples,
                },
            )
            self.assertEqual(st_stale, 409)
            self.assertEqual(body_stale["code"], "stale_rule_version")
        finally:
            app.close()

    def test_real_port_threading_http_server_smoke(self) -> None:
        server, app = create_http_server(host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/routes", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                routes_data = json.loads(resp.read().decode("utf-8"))
                self.assertIn("/api/ingots/batches", [r["path"] for r in routes_data["routes"]])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            app.close()


if __name__ == "__main__":
    unittest.main()
