"""Tests for extreme-value robustness: no Decimal crash and bounded time/memory."""

from __future__ import annotations

import math
import unittest
from decimal import Decimal

from ge_czochralski.crucible_reduce import CrucibleReduceService, safe_quantize
from ge_czochralski.crucible_reduce.decimal_fold import (
    DECIMAL_PREC,
    InvalidOperation,
    QUANT_10,
)
from ge_czochralski.dopant_norm import DopantNormService, ScalingBaseline
from ge_czochralski.ingot_ledger import IngotLedgerService
from ge_czochralski.puller_audit import PullerAuditService
from ge_czochralski.puller_intake import IntakeWindowSpec, PullerIntakeService, PullerSample


def _baseline() -> ScalingBaseline:
    return ScalingBaseline("rv-1", 12.5, 2.5, 3.2, 0.8, 1225.0, 5.0)


class TestSafeQuantize(unittest.TestCase):
    def test_normal_value_quantized_without_precision_loss(self) -> None:
        self.assertEqual(safe_quantize(Decimal("12.5")), Decimal("12.5000000000"))
        tiny = Decimal("0.0000010000")
        self.assertEqual(safe_quantize(tiny), tiny)

    def test_overflowing_magnitude_is_saturated_instead_of_raising(self) -> None:
        # A raw quantize on 1e20 under 28-digit precision raises InvalidOperation.
        with self.assertRaises(InvalidOperation):
            Decimal("1e20").quantize(QUANT_10)
        saturated = safe_quantize(Decimal("1e20"))
        self.assertTrue(math.isfinite(float(saturated)))
        # Saturated value keeps the full working precision and carries the 10-dp quantum.
        self.assertLessEqual(len(saturated.as_tuple().digits), DECIMAL_PREC)
        self.assertEqual(safe_quantize(Decimal("-1e20")), -saturated)

    def test_non_finite_decimal_becomes_zero(self) -> None:
        self.assertEqual(safe_quantize(Decimal("NaN")), Decimal("0").quantize(QUANT_10))
        self.assertEqual(safe_quantize(Decimal("Inf")), Decimal("0").quantize(QUANT_10))


class TestExtremeValuePipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.intake = PullerIntakeService()
        self.norm = DopantNormService()
        self.reducer = CrucibleReduceService(self.norm)
        self.baseline = _baseline()

    def test_extreme_finite_reading_does_not_crash_reduction(self) -> None:
        samples = [
            PullerSample("E1", "ING-E", "crucible_rim", 101.0, 12.0, 1225.0, 24.0, 18.0, 1e20, 3.2, 0),
            PullerSample("E2", "ING-E", "crucible_rim", 102.0, 12.0, 1225.0, 24.0, 18.0, 12.5, 3.2, 0),
            PullerSample("E3", "ING-E", "crucible_rim", 103.0, 12.0, 1225.0, 24.0, 18.0, 12.6, 1e18, 0),
        ]
        frames = self.intake.pack_single_frame(samples, "ING-E", 100.0, 200.0, 4, pad_to_fixed_size=False)
        summary = self.reducer.normalize_and_reduce(frames, self.baseline, "ING-E")
        self.assertEqual(summary.valid_count, 3)
        self.assertTrue(math.isfinite(summary.oxygen_mean_ppm))
        self.assertTrue(math.isfinite(summary.carbon_mean_ppm))
        self.assertEqual(len(summary.digest_sha256), 64)

    def test_end_to_end_pipeline_absorbs_extreme_bad_numbers(self) -> None:
        ledger = IngotLedgerService(":memory:")
        try:
            audit = PullerAuditService(ledger)
            samples = [
                PullerSample(
                    f"X{i}", "ING-BIG", "crucible_rim", 100.0 + i, 12.0, 1225.0, 24.0, 18.0,
                    1e20 if i == 0 else 12.5,
                    1e16 if i == 1 else 3.2,
                    0,
                )
                for i in range(8)
            ]
            report = audit.execute_pipeline_batch(
                "b-extreme", "ING-BIG", samples, 100.0, 200.0, microbatch_size=8
            )
            self.assertEqual(report.valid_reduced, 8)
            self.assertTrue(report.committed)
            ckpt = ledger.get_checkpoint("ING-BIG")
            assert ckpt is not None
            self.assertTrue(math.isfinite(ckpt.oxygen_mean_ppm))
            self.assertTrue(math.isfinite(ckpt.thermal_grad_accum))
        finally:
            ledger.close()

    def test_extreme_mixed_run_benchmark_stays_linear_against_clean_baseline(self) -> None:
        ledger = IngotLedgerService(":memory:")
        try:
            audit = PullerAuditService(ledger)
            clean = audit.run_scaling_benchmark(items=400, batch_size=32)
            extreme = audit.run_extreme_value_benchmark(items=400, batch_size=32, extreme_every=25)
            # Throughput and peak memory must stay within a small factor of the clean baseline,
            # i.e. mixing in extreme bad numbers must not blow up time or memory.
            self.assertGreaterEqual(extreme.throughput_items_per_sec, clean.throughput_items_per_sec * 0.5)
            self.assertLessEqual(extreme.peak_memory_kb, clean.peak_memory_kb * 2.0 + 1.0)
            self.assertLess(extreme.linear_time_ratio, 10.0)
            self.assertLess(extreme.linear_mem_ratio, 8.0)
        finally:
            ledger.close()


if __name__ == "__main__":
    unittest.main()
