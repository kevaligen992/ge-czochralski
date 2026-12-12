"""Unit tests for thermal_accum clipping, decay schedule, idempotency, and version reset."""

from __future__ import annotations

import unittest

from ge_czochralski.crucible_reduce import ReducedShardSummary
from ge_czochralski.ingot_ledger import (
    IngotLedgerService,
    OptimisticLockError,
    RuleVersionRecord,
    StaleRuleVersionError,
)
from ge_czochralski.thermal_accum import ThermalAccumService


def _summary(
    ingot_id: str = "ING-T1",
    rule_version: str = "rv-1",
    valid_count: int = 10,
    o_mean: float = 12.6,
    c_mean: float = 3.2,
    flux: float = 1.2,
) -> ReducedShardSummary:
    return ReducedShardSummary(
        ingot_id=ingot_id,
        rule_version=rule_version,
        valid_count=valid_count,
        masked_count=0,
        oxygen_mean_ppm=o_mean,
        oxygen_std_ppm=0.2,
        oxygen_sum_dec=f"{o_mean * valid_count:.10f}",
        carbon_mean_ppm=c_mean,
        carbon_std_ppm=0.05,
        carbon_sum_dec=f"{c_mean * valid_count:.10f}",
        temp_mean_k=1225.2,
        temp_std_k=0.3,
        log_oc_mean=1.37,
        thermal_flux_mean=flux,
        digest_sha256="a" * 64,
    )


class TestThermalAccum(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = IngotLedgerService(":memory:")
        self.accum = ThermalAccumService(self.ledger)

    def tearDown(self) -> None:
        self.ledger.close()

    def test_gradient_clipping_enforced_on_large_thermal_flux(self) -> None:
        res = self.accum.apply_summary_step("b-clip", _summary(flux=40.0))
        self.assertTrue(res.plan.was_clipped)
        self.assertEqual(res.plan.clipped_gradient, 4.5)
        self.assertGreater(res.checkpoint.thermal_grad_accum, 0.0)
        self.assertLessEqual(res.checkpoint.thermal_grad_accum, 4.5)

    def test_idempotent_batch_resubmission_does_not_double_count(self) -> None:
        s = _summary(valid_count=8, o_mean=12.8)
        first = self.accum.apply_summary_step("b-idem-1", s)
        second = self.accum.apply_summary_step("b-idem-1", s)
        self.assertFalse(first.idempotent_replay)
        self.assertTrue(second.idempotent_replay)
        self.assertEqual(first.checkpoint.valid_samples, 8)
        self.assertEqual(second.checkpoint.valid_samples, 8)
        self.assertEqual(second.checkpoint.revision, first.checkpoint.revision)

    def test_optimistic_lock_rejects_stale_expected_revision(self) -> None:
        self.accum.apply_summary_step("b-1", _summary(valid_count=5))
        with self.assertRaises(OptimisticLockError):
            self.accum.apply_summary_step("b-2", _summary(valid_count=5), expected_revision=0)

    def test_stale_rule_version_batch_rejected(self) -> None:
        self.ledger.register_rule_version(
            RuleVersionRecord("rv-2", "active", 12.5, 3.2, 1225.0, 0.8, 4.0, 3.5),
            activate=True,
        )
        with self.assertRaises(StaleRuleVersionError):
            self.accum.apply_summary_step("b-stale", _summary(rule_version="rv-1"))

    def test_version_switch_isolates_prior_accumulator_epoch(self) -> None:
        r1 = self.accum.apply_summary_step("b-v1", _summary(rule_version="rv-1", valid_count=10, o_mean=13.0))
        self.assertEqual(r1.checkpoint.valid_samples, 10)
        self.ledger.register_rule_version(
            RuleVersionRecord("rv-2", "active", 12.5, 3.2, 1225.0, 0.75, 4.0, 3.5),
            activate=True,
        )
        r2 = self.accum.apply_summary_step("b-v2", _summary(rule_version="rv-2", valid_count=6, o_mean=12.2))
        self.assertTrue(r2.plan.version_epoch_reset)
        self.assertEqual(r2.checkpoint.valid_samples, 6)
        self.assertAlmostEqual(r2.checkpoint.oxygen_mean_ppm, 12.2, places=6)
        self.assertEqual(r2.checkpoint.revision, 2)

    def test_decay_alpha_tapers_across_consecutive_steps(self) -> None:
        r1 = self.accum.apply_summary_step("b-step-1", _summary(valid_count=4, flux=1.0))
        r2 = self.accum.apply_summary_step("b-step-2", _summary(valid_count=4, flux=1.0))
        self.assertGreater(r1.plan.effective_alpha, r2.plan.effective_alpha)
        self.assertEqual(r2.checkpoint.valid_samples, 8)


if __name__ == "__main__":
    unittest.main()
