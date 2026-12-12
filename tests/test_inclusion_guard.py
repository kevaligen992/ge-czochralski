"""Unit tests for inclusion_guard drift gating, quarantine, retraction, and rollback."""

from __future__ import annotations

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
        digest_sha256="b" * 64,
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


if __name__ == "__main__":
    unittest.main()
