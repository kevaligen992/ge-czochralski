"""Command-line entry point for demo, bench, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Sequence

from ge_czochralski.http_api import PullerApiApplication, create_http_server
from ge_czochralski.ingot_ledger import (
    IngotLedgerService,
    RuleVersionRecord,
    StaleRuleVersionError,
)
from ge_czochralski.puller_audit import PullerAuditService
from ge_czochralski.puller_intake import PullerSample


def run_demo(db_path: str = ":memory:") -> dict[str, Any]:
    """Execute an end-to-end Ge Czochralski alignment pipeline on synthetic telemetry."""
    ledger = IngotLedgerService(db_path=db_path)
    try:
        audit = PullerAuditService(ledger=ledger)
        ingot_id = "GE26-CZ-01"
        samples = audit.generate_synthetic_puller_run(
            ingot_id=ingot_id,
            count=48,
            start_epoch=1000.0,
            step_sec=2.0,
            seed=1701,
            inject_sentinels=4,
        )
        batch1 = audit.execute_pipeline_batch(
            batch_id="batch-demo-01",
            ingot_id=ingot_id,
            samples=samples[:26],
            window_start=1000.0,
            window_end=1200.0,
            microbatch_size=6,
            shard_count=3,
        )
        batch2 = audit.execute_pipeline_batch(
            batch_id="batch-demo-02",
            ingot_id=ingot_id,
            samples=samples[26:],
            window_start=1000.0,
            window_end=1200.0,
            microbatch_size=6,
            shard_count=3,
        )
        outlier_samples = [
            PullerSample(
                sample_id=f"{ingot_id}#SPIKE-{i}",
                ingot_id=ingot_id,
                furnace_zone="crucible_rim",
                epoch_sec=1150.0 + i,
                seed_rpm=12.0,
                crucible_temp_k=1252.0,
                pull_rate_mmh=24.0,
                melt_gap_mm=18.0,
                oxygen_ppm=36.5,
                carbon_ppm=9.8,
                sensor_flag=0,
            )
            for i in range(4)
        ]
        outlier_report = audit.execute_pipeline_batch(
            batch_id="batch-demo-outlier",
            ingot_id=ingot_id,
            samples=outlier_samples,
            window_start=1000.0,
            window_end=1200.0,
            microbatch_size=4,
            shard_count=1,
        )
        reconcile = audit.reconcile_ingot_checkpoint(
            ingot_id=ingot_id,
            reference_samples=samples,
            window_start=1000.0,
            window_end=1200.0,
        )
        return {
            "mode": "demo",
            "ingot_id": ingot_id,
            "active_version": ledger.get_active_rule_version().version_id,
            "batches": [batch1.to_dict(), batch2.to_dict(), outlier_report.to_dict()],
            "quarantine_count": len(ledger.list_quarantines(ingot_id)),
            "reconciliation": reconcile.to_dict(),
        }
    finally:
        ledger.close()


def run_bench(items: int = 1000, batch_size: int = 32, inject_extremes: bool = False) -> dict[str, Any]:
    """Run O(N) streaming throughput, P95 latency, and tracemalloc memory benchmark."""
    ledger = IngotLedgerService(":memory:")
    try:
        audit = PullerAuditService(ledger=ledger)
        if inject_extremes:
            report = audit.run_extreme_value_benchmark(items=items, batch_size=batch_size)
        else:
            report = audit.run_scaling_benchmark(items=items, batch_size=batch_size)
        return {"mode": "bench-extreme" if inject_extremes else "bench", **report.to_dict()}
    finally:
        ledger.close()


def run_fault_replay() -> dict[str, Any]:
    """Replay 5-mode equivalence, version rollback dirty-batch isolation, and retraction."""
    ledger = IngotLedgerService(":memory:")
    try:
        audit = PullerAuditService(ledger=ledger)
        ingot_id = "GE26-REPLAY-07"
        samples = audit.generate_synthetic_puller_run(
            ingot_id=ingot_id,
            count=37,
            start_epoch=2000.0,
            step_sec=1.0,
            seed=7701,
            inject_sentinels=3,
        )
        five_mode = audit.run_five_mode_equivalence(
            ingot_id=ingot_id,
            samples=samples,
            window_start=2000.0,
            window_end=2100.0,
            microbatch_size=5,
        )
        ledger.register_rule_version(
            RuleVersionRecord(
                version_id="rv-2",
                status="active",
                oxygen_scale_ref=12.6,
                carbon_scale_ref=3.25,
                temp_scale_ref=1226.0,
                decay_alpha=0.80,
                grad_clip_limit=4.0,
                drift_z_limit=3.2,
                note="candidate rule v2",
            ),
            activate=True,
        )
        audit.execute_pipeline_batch(
            batch_id="batch-v2-01",
            ingot_id=ingot_id,
            samples=samples[:15],
            window_start=2000.0,
            window_end=2100.0,
            rule_version="rv-2",
        )
        rollback_report = audit.guard.rollback_rule_version("rv-1", reason="fault_replay_rollback")
        stale_blocked = False
        try:
            audit.execute_pipeline_batch(
                batch_id="batch-v2-stale",
                ingot_id=ingot_id,
                samples=samples[15:25],
                window_start=2000.0,
                window_end=2100.0,
                rule_version="rv-2",
            )
        except StaleRuleVersionError:
            stale_blocked = True

        clean_after_rb = audit.execute_pipeline_batch(
            batch_id="batch-v1-clean",
            ingot_id=ingot_id,
            samples=samples[:20],
            window_start=2000.0,
            window_end=2100.0,
            rule_version="rv-1",
        )
        late_commit = audit.execute_pipeline_batch(
            batch_id="batch-v1-late",
            ingot_id=ingot_id,
            samples=samples[20:30],
            window_start=2000.0,
            window_end=2100.0,
            rule_version="rv-1",
        )
        retraction = audit.guard.retract_late_batch(
            retraction_id="ret-001",
            batch_id="batch-v1-late",
            reason="late_window_correction",
        )
        return {
            "mode": "fault-replay",
            "five_mode_equivalence": five_mode.to_dict(),
            "rollback": rollback_report.to_dict(),
            "stale_version_blocked": stale_blocked,
            "post_rollback_valid_samples": (
                clean_after_rb.checkpoint["valid_samples"] if clean_after_rb.checkpoint else 0
            ),
            "late_batch_committed": late_commit.committed,
            "post_retraction_valid_samples": retraction.checkpoint.valid_samples,
            "retraction_restored_clean": (
                clean_after_rb.checkpoint is not None
                and retraction.checkpoint.valid_samples
                == clean_after_rb.checkpoint["valid_samples"]
            ),
        }
    finally:
        ledger.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ge_czochralski.cli",
        description="Ge Czochralski thermal-shield inclusion alignment CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Run end-to-end alignment demo pipeline")
    bench_p = sub.add_parser("bench", help="Run O(N) latency and memory benchmark")
    bench_p.add_argument("--items", type=int, default=1000)
    bench_p.add_argument("--batch-size", type=int, default=32)
    bench_p.add_argument(
        "--inject-extremes",
        action="store_true",
        help="Mix extreme bad magnitudes (e.g. 1e20 ppm) into the benchmark stream",
    )
    sub.add_parser("fault-replay", help="Replay 5-mode equivalence and version rollback guard")
    serve_p = sub.add_parser("serve", help="Start stdlib ThreadingHTTPServer")
    serve_p.add_argument("--host", default="0.0.0.0")
    serve_p.add_argument("--port", type=int, default=18600)
    serve_p.add_argument("--db-path", default=os.environ.get("GE_CZ_DB_PATH", ":memory:"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "demo":
        print(json.dumps(run_demo(), ensure_ascii=False, indent=2))
        return 0
    if args.command == "bench":
        print(json.dumps(
            run_bench(items=args.items, batch_size=args.batch_size, inject_extremes=args.inject_extremes),
            ensure_ascii=False, indent=2,
        ))
        return 0
    if args.command == "fault-replay":
        print(json.dumps(run_fault_replay(), ensure_ascii=False, indent=2))
        return 0
    if args.command == "serve":
        app = PullerApiApplication(db_path=args.db_path)
        server, _ = create_http_server(host=args.host, port=args.port, app=app)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            return 0
        finally:
            server.server_close()
            app.close()
    return 1


if __name__ == "__main__":
    sys.exit(main())
