"""Unit tests for inclusion_guard drift gating, quarantine, retraction, and rollback."""

from __future__ import annotations

import threading
import unittest

from ge_czochralski.crucible_reduce import ReducedShardSummary
from ge_czochralski.inclusion_guard import InclusionGuardService
from ge_czochralski.ingot_ledger import (
    IngotLedgerService,
    RuleVersionRecord,
    StaleRuleVersionError,
)


def _summary(
    ingot_id: str = "ING-G1",
    rule_version: str = "rv-1",
    valid_count: int = 10,
    o_mean: float = 12.5,
    c_mean: float = 3.2,
    o_std: float = 0.15,
    c_std: float = 0.05,
    digest: str = "b" * 64,
) -> ReducedShardSummary:
    return ReducedShardSummary(
        ingot_id=ingot_id,
        rule_version=rule_version,
        valid_count=valid_count,
        masked_count=0,
        oxygen_mean_ppm=o_mean,
        oxygen_std_ppm=o_std,
        oxygen_sum_dec=f"{o_mean * valid_count:.10f}",
        carbon_mean_ppm=c_mean,
        carbon_std_ppm=c_std,
        carbon_sum_dec=f"{c_mean * valid_count:.10f}",
        temp_mean_k=1225.0,
        temp_std_k=0.2,
        log_oc_mean=1.36,
        thermal_flux_mean=0.4,
        digest_sha256=digest,
    )


class TestInclusionGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = IngotLedgerService(":memory:")
        self.guard = InclusionGuardService(self.ledger)

    def tearDown(self) -> None:
        self.ledger.close()

    def test_in_tolerance_shard_accepted_and_committed(self) -> None:
        report = self.guard.evaluate_and_commit("b-ok-1", _summary(o_mean=12.6, c_mean=3.25))
        self.assertTrue(report.committed)
        self.assertEqual(report.decision.status, "accepted")
        self.assertEqual(report.decision.applied_weight, 1.0)
        assert report.checkpoint is not None
        self.assertEqual(report.checkpoint.valid_samples, 10)

    def test_severe_outlier_shard_quarantined_without_polluting_checkpoint(self) -> None:
        base = self.guard.evaluate_and_commit("b-base", _summary(o_mean=12.5, c_mean=3.2))
        assert base.checkpoint is not None
        outlier = self.guard.evaluate_and_commit("b-spike", _summary(o_mean=32.0, c_mean=9.5))
        self.assertFalse(outlier.committed)
        self.assertTrue(outlier.decision.is_quarantined)
        self.assertEqual(outlier.decision.applied_weight, 0.0)
        ckpt = self.ledger.get_checkpoint("ING-G1")
        assert ckpt is not None
        self.assertEqual(ckpt.valid_samples, base.checkpoint.valid_samples)
        self.assertEqual(ckpt.oxygen_mean_ppm, base.checkpoint.oxygen_mean_ppm)
        self.assertEqual(len(self.ledger.list_quarantines("ING-G1")), 1)

    def test_moderate_drift_shard_downweighted_and_logged(self) -> None:
        self.guard.evaluate_and_commit("b-base", _summary(o_mean=12.5, c_mean=3.2))
        # Combined z ~ (4.5 / 1.2) = 3.75, between limit 3.5 and hard limit 4.725
        mod = self.guard.evaluate_and_commit("b-mod", _summary(o_mean=17.0, c_mean=3.2))
        self.assertTrue(mod.committed)
        self.assertEqual(mod.decision.status, "downweighted")
        self.assertLess(mod.decision.applied_weight, 1.0)
        self.assertEqual(len(self.ledger.list_quarantines("ING-G1")), 1)

    def test_late_batch_retraction_restores_exact_pre_late_means(self) -> None:
        r1 = self.guard.evaluate_and_commit("b-1", _summary(valid_count=10, o_mean=12.4, c_mean=3.1))
        r2 = self.guard.evaluate_and_commit("b-late", _summary(valid_count=5, o_mean=14.2, c_mean=3.5))
        assert r1.checkpoint is not None and r2.checkpoint is not None
        self.assertEqual(r2.checkpoint.valid_samples, 15)
        ret = self.guard.retract_late_batch("ret-01", "b-late", reason="arrived_after_cutoff")
        self.assertEqual(ret.checkpoint.valid_samples, 10)
        self.assertAlmostEqual(ret.checkpoint.oxygen_mean_ppm, 12.4, places=9)
        self.assertAlmostEqual(ret.checkpoint.carbon_mean_ppm, 3.1, places=9)
        self.assertEqual(len(self.ledger.list_retractions("ING-G1")), 1)

    def test_rollback_guard_blocks_stale_version_dirty_batches(self) -> None:
        self.ledger.register_rule_version(
            RuleVersionRecord("rv-2", "active", 12.5, 3.2, 1225.0, 0.8, 4.0, 3.5),
            activate=True,
        )
        self.guard.evaluate_and_commit("b-v2", _summary(rule_version="rv-2"))
        rb = self.guard.rollback_rule_version("rv-1", reason="drift_regression")
        self.assertEqual(rb.previous_version, "rv-2")
        self.assertEqual(rb.active_version, "rv-1")
        with self.assertRaises(StaleRuleVersionError):
            self.guard.evaluate_and_commit("b-v2-late", _summary(rule_version="rv-2"))

    def test_empty_summary_skipped_cleanly_without_commit(self) -> None:
        report = self.guard.evaluate_and_commit("b-empty", _summary(valid_count=0))
        self.assertFalse(report.committed)
        self.assertEqual(report.decision.status, "empty_skipped")
        self.assertIsNone(self.ledger.get_checkpoint("ING-G1"))

    def test_committed_batch_retry_returns_original_decision_without_flip(self) -> None:
        """A downweighted-then-committed batch must replay the same verdict on retry."""
        first = self.guard.evaluate_and_commit("b-mod", _summary(o_mean=17.0))
        self.assertEqual(first.decision.status, "downweighted")
        self.assertTrue(first.committed)
        self.assertFalse(first.idempotent_replay)
        ckpt_before = self.ledger.get_checkpoint("ING-G1")
        assert ckpt_before is not None

        retry = self.guard.evaluate_and_commit("b-mod", _summary(o_mean=17.0))
        self.assertTrue(retry.idempotent_replay)
        self.assertEqual(retry.decision.status, first.decision.status)
        self.assertEqual(retry.decision.applied_weight, first.decision.applied_weight)
        self.assertEqual(retry.decision.reason_code, first.decision.reason_code)
        # Accumulation and isolation side effects happened exactly once.
        ckpt_after = self.ledger.get_checkpoint("ING-G1")
        assert ckpt_after is not None
        self.assertEqual(ckpt_after.revision, ckpt_before.revision)
        self.assertEqual(ckpt_after.valid_samples, ckpt_before.valid_samples)
        self.assertEqual(len(self.ledger.list_quarantines("ING-G1")), 1)

    def test_quarantined_batch_retry_replays_without_double_isolation(self) -> None:
        first = self.guard.evaluate_and_commit("b-spike", _summary(o_mean=32.0, c_mean=9.5))
        self.assertTrue(first.decision.is_quarantined)
        retry = self.guard.evaluate_and_commit("b-spike", _summary(o_mean=32.0, c_mean=9.5))
        self.assertTrue(retry.idempotent_replay)
        self.assertTrue(retry.decision.is_quarantined)
        self.assertFalse(retry.committed)
        self.assertEqual(len(self.ledger.list_quarantines("ING-G1")), 1)
        self.assertIsNone(self.ledger.get_checkpoint("ING-G1"))

    def test_sustained_same_direction_shift_is_confirmed_then_accepted(self) -> None:
        """Three consecutive same-direction moderate shards confirm a real process shift."""
        decisions = []
        for idx, om in enumerate((17.0, 17.05, 17.0)):
            report = self.guard.evaluate_and_commit(
                f"b-shift-{idx}",
                _summary(digest=f"{idx:064d}", o_mean=om),
            )
            decisions.append(report.decision)
        self.assertEqual([d.status for d in decisions], ["downweighted", "downweighted", "accepted"])
        self.assertEqual([d.drift_streak for d in decisions], [1, 2, 3])
        self.assertFalse(decisions[0].shift_confirmed)
        self.assertTrue(decisions[2].shift_confirmed)
        self.assertEqual(decisions[2].reason_code, "confirmed_process_shift")
        # After re-anchoring, subsequent good crystals at the new level are accepted outright.
        follow = self.guard.evaluate_and_commit("b-shift-3", _summary(digest="3" * 64, o_mean=17.05))
        self.assertEqual(follow.decision.status, "accepted")
        self.assertEqual(follow.decision.applied_weight, 1.0)
        self.assertEqual(follow.decision.drift_streak, 0)

    def test_direction_reversal_restarts_confirmation_streak(self) -> None:
        """Opposite-direction moderate shards must not accumulate confirmation evidence."""
        up = self.guard.evaluate_and_commit("b-up-1", _summary(digest="1" * 64, o_mean=17.0))
        self.assertEqual(up.decision.drift_direction, 1)
        self.assertEqual(up.decision.drift_streak, 1)
        down = self.guard.evaluate_and_commit(
            "b-down-1", _summary(digest="2" * 64, o_mean=8.0)
        )
        self.assertEqual(down.decision.drift_direction, -1)
        self.assertEqual(down.decision.drift_streak, 1)
        self.assertFalse(down.decision.shift_confirmed)

    def test_severe_outlier_never_accepted_even_amid_sustained_shift(self) -> None:
        """A genuinely bad shard stays hard-quarantined regardless of prior streak."""
        for idx in range(2):
            self.guard.evaluate_and_commit(
                f"b-mod-{idx}", _summary(digest=f"{idx:064d}", o_mean=17.0)
            )
        # One severe spike must reset the streak and be quarantined, not ride the shift in.
        spike = self.guard.evaluate_and_commit(
            "b-spike", _summary(digest="9" * 64, o_mean=32.0, c_mean=9.5)
        )
        self.assertTrue(spike.decision.is_quarantined)
        self.assertEqual(spike.decision.drift_streak, 0)
        gate = self.ledger.get_drift_gate_state("ING-G1")
        assert gate is not None
        self.assertEqual(gate.streak, 0)

    def test_in_tolerance_shard_resets_pending_drift_streak(self) -> None:
        self.guard.evaluate_and_commit("b-mod-1", _summary(digest="1" * 64, o_mean=17.0))
        self.guard.evaluate_and_commit("b-ok", _summary(digest="2" * 64, o_mean=12.6, c_mean=3.25))
        gate = self.ledger.get_drift_gate_state("ING-G1")
        assert gate is not None
        self.assertEqual(gate.streak, 0)
        self.assertEqual(gate.direction, 0)

    def test_drift_gate_state_isolated_per_rule_version(self) -> None:
        self.guard.evaluate_and_commit("b-v1-mod", _summary(digest="1" * 64, o_mean=17.0))
        self.ledger.register_rule_version(
            RuleVersionRecord("rv-2", "active", 12.5, 3.2, 1225.0, 0.8, 4.0, 3.5),
            activate=True,
        )
        # rv-2 must start a fresh gate epoch rather than inherit the rv-1 streak/anchor.
        report = self.guard.evaluate_and_commit(
            "b-v2", _summary(rule_version="rv-2", digest="2" * 64, o_mean=17.0)
        )
        self.assertEqual(report.rule_version, "rv-2")
        self.assertEqual(report.decision.drift_streak, 1)
        gate = self.ledger.get_drift_gate_state("ING-G1")
        assert gate is not None
        self.assertEqual(gate.rule_version, "rv-2")

    def test_concurrent_batches_serialize_and_commit_exactly_once_each(self) -> None:
        """Parallel reports must not interleave decisions or double-apply side effects."""
        errors: list[Exception] = []

        def _worker(batch_id: str) -> None:
            try:
                self.guard.evaluate_and_commit(
                    batch_id, _summary(digest=batch_id.ljust(64, "0")[:64], o_mean=12.6)
                )
            except Exception as exc:  # pragma: no cover - surfaced via assertion below
                errors.append(exc)

        threads = [
            threading.Thread(target=_worker, args=(f"b-concurrent-{i}",))
            for i in range(12)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
        self.assertEqual(errors, [])
        ckpt = self.ledger.get_checkpoint("ING-G1")
        assert ckpt is not None
        # Twelve distinct batches, ten valid samples each, all accepted at full weight.
        self.assertEqual(ckpt.valid_samples, 120)
        self.assertEqual(ckpt.revision, 12)

    def test_concurrent_reports_against_rollback_never_mix_versions(self) -> None:
        """A rollback racing with batch commits never produces a mixed-version checkpoint."""
        self.ledger.register_rule_version(
            RuleVersionRecord("rv-2", "active", 12.5, 3.2, 1225.0, 0.8, 4.0, 3.5),
            activate=True,
        )
        outcomes: list[str] = []
        outcome_lock = threading.Lock()

        def _submit(seq: int) -> None:
            try:
                report = self.guard.evaluate_and_commit(
                    f"b-race-{seq}",
                    _summary(rule_version="rv-2", digest=f"{seq:064d}"),
                )
                with outcome_lock:
                    outcomes.append(f"committed:{report.rule_version}")
            except StaleRuleVersionError:
                with outcome_lock:
                    outcomes.append("stale_blocked")

        def _rollback() -> None:
            self.guard.rollback_rule_version("rv-1", reason="concurrent_rollback_test")
            with outcome_lock:
                outcomes.append("rolled_back")

        threads = [threading.Thread(target=_submit, args=(i,)) for i in range(10)]
        threads.append(threading.Thread(target=_rollback))
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        self.assertEqual(len(outcomes), 11)
        self.assertIn("rolled_back", outcomes)
        # Every committed batch must carry the version active at commit time; no rv-2
        # batch may land after the rollback, and no checkpoint may straddle versions.
        for outcome in outcomes:
            if outcome.startswith("committed:"):
                self.assertIn(outcome, ("committed:rv-1", "committed:rv-2"))
        self.assertEqual(self.ledger.get_active_rule_version().version_id, "rv-1")
        ckpt = self.ledger.get_checkpoint("ING-G1")
        if ckpt is not None and ckpt.valid_samples > 0:
            self.assertEqual(ckpt.rule_version, "rv-2")
            # Each rv-2 batch contributes exactly ten samples; no double counting under contention.
            self.assertEqual(ckpt.valid_samples % 10, 0)
            self.assertEqual(
                ckpt.valid_samples,
                10 * sum(1 for o in outcomes if o == "committed:rv-2"),
            )


if __name__ == "__main__":
    unittest.main()
