"""Unit tests for dopant_norm sentinel masking, zero-variance guard, and log-ratio safety."""

from __future__ import annotations

import math
import unittest

from ge_czochralski.dopant_norm import DopantNormService, ScalingBaseline
from ge_czochralski.ingot_ledger import RuleVersionRecord
from ge_czochralski.puller_intake import (
    IntakeWindowSpec,
    PullerIntakeService,
    PullerSample,
)


def _rule(version_id: str = "rv-1") -> RuleVersionRecord:
    return RuleVersionRecord(
        version_id=version_id,
        status="active",
        oxygen_scale_ref=12.5,
        carbon_scale_ref=3.2,
        temp_scale_ref=1225.0,
        decay_alpha=0.85,
        grad_clip_limit=4.5,
        drift_z_limit=3.5,
    )


class TestDopantNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.intake = PullerIntakeService()
        self.norm = DopantNormService()
        self.rule = _rule()

    def test_padding_slots_yield_strictly_zero_contribution(self) -> None:
        samples = [
            PullerSample("S1", "ING-01", "shield_mid", 101.0, 12.0, 1225.5, 24.0, 18.0, 13.0, 3.3),
        ]
        frames = self.intake.pack_single_frame(samples, "ING-01", 100.0, 200.0, microbatch_size=4)
        nf = self.norm.normalize_frame(frames[0], self.norm.baseline_from_rule(self.rule))
        self.assertEqual(nf.diagnostics.valid_slots, 1)
        self.assertEqual(nf.diagnostics.padded_masked, 3)
        for pad_pt in nf.points[1:]:
            self.assertFalse(pad_pt.valid)
            self.assertEqual(pad_pt.oxygen_ppm, 0.0)
            self.assertEqual(pad_pt.scaled_oxygen, 0.0)
            self.assertEqual(pad_pt.thermal_flux_index, 0.0)

    def test_sensor_sentinels_and_non_finite_values_masked(self) -> None:
        samples = [
            PullerSample("S-OK", "ING-01", "shield_mid", 101.0, 12.0, 1225.0, 24.0, 18.0, 12.5, 3.2, 0),
            PullerSample("S-FLAG", "ING-01", "shield_mid", 102.0, 12.0, 1225.0, 24.0, 18.0, 12.5, 3.2, 2),
            PullerSample("S-NAN", "ING-01", "shield_mid", 103.0, 12.0, float("nan"), 24.0, 18.0, 12.5, 3.2, 0),
            PullerSample("S-NEG", "ING-01", "shield_mid", 104.0, 12.0, 1225.0, 24.0, 18.0, -5.0, 3.2, 0),
            PullerSample("S-INF", "ING-01", "shield_mid", 105.0, 12.0, 1225.0, 24.0, 18.0, float("inf"), 3.2, 0),
        ]
        frames = self.intake.pack_single_frame(samples, "ING-01", 100.0, 200.0, 8, pad_to_fixed_size=False)
        nf = self.norm.normalize_frame(frames[0], self.norm.baseline_from_rule(self.rule))
        self.assertEqual(nf.diagnostics.valid_slots, 1)
        self.assertEqual(nf.diagnostics.sentinel_masked, 4)
        self.assertEqual([p.sample_id for p in nf.valid_points], ["S-OK"])

    def test_zero_variance_constant_batch_guarded_without_nan(self) -> None:
        samples = [
            PullerSample(f"S{i}", "ING-01", "shield_mid", 100.0 + i, 12.0, 1225.0, 24.0, 18.0, 12.5, 3.2)
            for i in range(6)
        ]
        frames = self.intake.pack_single_frame(samples, "ING-01", 100.0, 200.0, 6, pad_to_fixed_size=False)
        emp = self.norm.fit_empirical_baseline(frames, self.rule)
        self.assertEqual(emp.oxygen_span, 0.0)
        nf = self.norm.normalize_frame(frames[0], emp)
        self.assertEqual(
            set(nf.diagnostics.zero_var_guarded_fields),
            {"oxygen_ppm", "carbon_ppm", "crucible_temp_k"},
        )
        for pt in nf.valid_points:
            self.assertTrue(pt.zero_var_guarded)
            self.assertEqual(pt.scaled_oxygen, 0.0)
            self.assertEqual(pt.scaled_carbon, 0.0)
            self.assertEqual(pt.scaled_temp, 0.0)

    def test_extreme_dopant_and_thermal_spikes_clamped_in_log_domain(self) -> None:
        samples = [
            PullerSample("SPIKE-HI", "ING-01", "crucible_rim", 101.0, 12.0, 2500.0, 9999.0, 0.01, 1e12, 0.0),
            PullerSample("SPIKE-LO", "ING-01", "crucible_rim", 102.0, 12.0, 500.0, 0.0, 18.0, 0.0, 1e12),
        ]
        frames = self.intake.pack_single_frame(samples, "ING-01", 100.0, 200.0, 4, pad_to_fixed_size=False)
        nf = self.norm.normalize_frame(frames[0], self.norm.baseline_from_rule(self.rule))
        self.assertEqual(nf.diagnostics.clamped_log_count, 2)
        for pt in nf.valid_points:
            self.assertTrue(math.isfinite(pt.log_oc_ratio))
            self.assertTrue(math.isfinite(pt.thermal_flux_index))
            self.assertLessEqual(abs(pt.log_oc_ratio), 12.0)
            self.assertLessEqual(abs(pt.thermal_flux_index), 50.0)

    def test_high_offset_small_variance_empirical_std_no_cancellation(self) -> None:
        base_t = 1225000.0
        deltas = (-0.002, -0.001, 0.0, 0.001, 0.002)
        samples = [
            PullerSample(f"T{i}", "ING-01", "shield_upper", 100.0 + i, 12.0, base_t + d, 24.0, 18.0, 12.5, 3.2)
            for i, d in enumerate(deltas)
        ]
        frames = self.intake.pack_single_frame(samples, "ING-01", 100.0, 200.0, 5, pad_to_fixed_size=False)
        emp = self.norm.fit_empirical_baseline(frames, self.rule)
        expected_std = math.sqrt(0.00001 / 5.0)
        self.assertAlmostEqual(emp.temp_span, expected_std, places=10)

    def test_rule_version_tagged_on_normalized_frames(self) -> None:
        rule_v2 = _rule("rv-2")
        baseline = ScalingBaseline("rv-2", 12.5, 2.5, 3.2, 0.8, 1225.0, 5.0)
        samples = [PullerSample("S1", "ING-01", "melt_collar", 110.0, 12.0, 1226.0, 24.0, 18.0, 12.7, 3.1)]
        spec = IntakeWindowSpec("ING-01", 100.0, 200.0, microbatch_size=2, pad_to_fixed_size=True)
        frames = self.intake.slice_window(samples, spec).frames
        normed = self.norm.normalize_frames(frames, baseline)
        self.assertEqual(normed[0].rule_version, rule_v2.version_id)


if __name__ == "__main__":
    unittest.main()
