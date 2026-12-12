"""Unit tests for puller_audit 5-mode equivalence, reconciliation, and O(N) scaling bench."""

from __future__ import annotations

import unittest

from ge_czochralski.ingot_ledger import IngotLedgerService
from ge_czochralski.puller_audit import PullerAuditService
from ge_czochralski.puller_intake import PullerSample


class TestPullerAudit(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = IngotLedgerService(":memory:")
        self.audit = PullerAuditService(self.ledger)

    def tearDown(self) -> None:
        self.ledger.close()

    def test_five_mode_equivalence_report_zero_drift(self) -> None:
        samples = self.audit.generate_synthetic_puller_run(
            "GE26-EQ", count=41, start_epoch=1000.0, step_sec=1.5, seed=303, inject_sentinels=3
        )
        report = self.audit.run_five_mode_equivalence(
            ingot_id="GE26-EQ",
            samples=samples,
            window_start=1000.0,
            window_end=1200.0,
            microbatch_size=7,
        )
        self.assertTrue(report.all_digests_equal)
        self.assertEqual(len(report.modes), 5)
        self.assertEqual(report.max_oxygen_diff, 0.0)
        self.assertEqual(report.max_carbon_diff, 0.0)
        self.assertEqual(report.max_temp_diff, 0.0)
        self.assertEqual(report.max_flux_diff, 0.0)

    def test_end_to_end_pipeline_reconciles_exactly_with_reference(self) -> None:
        samples = self.audit.generate_synthetic_puller_run(
            "GE26-REC", count=30, start_epoch=500.0, step_sec=2.0, seed=505, inject_sentinels=2
        )
        self.audit.execute_pipeline_batch(
            "b-1", "GE26-REC", samples[:16], window_start=500.0, window_end=700.0, microbatch_size=5
        )
        self.audit.execute_pipeline_batch(
            "b-2", "GE26-REC", samples[16:], window_start=500.0, window_end=700.0, microbatch_size=5
        )
        rec = self.audit.reconcile_ingot_checkpoint("GE26-REC", samples, 500.0, 700.0)
        self.assertTrue(rec.aligned)
        self.assertEqual(rec.checkpoint_valid_samples, 30)
        self.assertLessEqual(rec.oxygen_drift_ppm, 1e-9)
        self.assertLessEqual(rec.carbon_drift_ppm, 1e-9)

    def test_pipeline_excludes_outside_window_samples_strictly(self) -> None:
        samples = self.audit.generate_synthetic_puller_run("GE26-WIN", count=10, start_epoch=100.0, step_sec=10.0)
        report = self.audit.execute_pipeline_batch(
            "b-win", "GE26-WIN", samples, window_start=120.0, window_end=160.0, microbatch_size=4
        )
        self.assertEqual(report.in_window_count, 4)
        self.assertEqual(report.excluded_outside_window, 6)
        self.assertEqual(report.valid_reduced, 4)

    def test_reconciliation_reflects_quarantined_outlier_exclusion(self) -> None:
        clean = self.audit.generate_synthetic_puller_run("GE26-Q", count=16, start_epoch=100.0, step_sec=1.0)
        self.audit.execute_pipeline_batch("b-clean", "GE26-Q", clean, 100.0, 200.0)
        spike = [
            PullerSample("GE26-Q#SPK", "GE26-Q", "crucible_rim", 150.0, 12.0, 1255.0, 24.0, 18.0, 42.0, 11.0)
        ]
        out = self.audit.execute_pipeline_batch("b-spike", "GE26-Q", spike, 100.0, 200.0)
        self.assertEqual(out.drift_status, "quarantined")
        rec = self.audit.reconcile_ingot_checkpoint("GE26-Q", clean, 100.0, 200.0)
        self.assertTrue(rec.aligned)
        self.assertEqual(rec.quarantine_count, 1)

    def test_scaling_benchmark_verifies_linear_memory_and_time(self) -> None:
        bench = self.audit.run_scaling_benchmark(items=400, batch_size=32)
        self.assertEqual(bench.items, 400)
        self.assertGreater(bench.throughput_items_per_sec, 100.0)
        self.assertGreater(bench.peak_memory_kb, 0.0)
        # 4x input size should stay far below quadratic (16x) in both time and memory
        self.assertLess(bench.linear_time_ratio, 10.0)
        self.assertLess(bench.linear_mem_ratio, 8.0)

    def test_reconcile_missing_checkpoint_reports_unaligned_when_reference_nonempty(self) -> None:
        samples = self.audit.generate_synthetic_puller_run("GE26-MISS", count=5, start_epoch=10.0, step_sec=1.0)
        rec = self.audit.reconcile_ingot_checkpoint("GE26-MISS", samples, 0.0, 100.0)
        self.assertFalse(rec.aligned)
        self.assertEqual(rec.checkpoint_valid_samples, 0)
        self.assertEqual(rec.reference_valid_samples, 5)

    def test_out_of_order_batch_commits_match_whole_furnace_ledger(self) -> None:
        """Reversed-arrival disjoint batches must accumulate to the same checkpoint."""
        samples = self.audit.generate_synthetic_puller_run(
            "GE26-OOO", count=28, start_epoch=1000.0, step_sec=2.0, seed=808
        )
        result = self.audit.verify_out_of_order_batch_equivalence(
            ingot_id="GE26-OOO",
            samples=samples,
            window_start=1000.0,
            window_end=1200.0,
            microbatch_size=6,
        )
        self.assertTrue(result["equivalent"])
        self.assertEqual(result["in_order"]["valid_samples"], result["reversed_order"]["valid_samples"])
        self.assertEqual(result["in_order"]["oxygen_sum_dec"], result["reversed_order"]["oxygen_sum_dec"])
        self.assertEqual(result["in_order"]["carbon_sum_dec"], result["reversed_order"]["carbon_sum_dec"])
        self.assertEqual(result["in_order"]["oxygen_mean_ppm"], result["reversed_order"]["oxygen_mean_ppm"])
        # Both paths processed every sample exactly once.
        self.assertEqual(result["in_order"]["valid_samples"], 28)


if __name__ == "__main__":
    unittest.main()
