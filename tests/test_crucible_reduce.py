"""Unit tests for crucible_reduce exact-decimal block folding and 5-mode invariance."""

from __future__ import annotations

import math
import random
import unittest

from ge_czochralski.crucible_reduce import CrucibleReduceService
from ge_czochralski.dopant_norm import DopantNormService, ScalingBaseline
from ge_czochralski.puller_intake import (
    IntakeWindowSpec,
    PullerIntakeService,
    PullerSample,
)


def _baseline(version: str = "rv-1") -> ScalingBaseline:
    return ScalingBaseline(version, 12.5, 2.5, 3.2, 0.8, 1225.0, 5.0)


def _make_samples(n: int = 29, ingot_id: str = "ING-CZ") -> list[PullerSample]:
    rng = random.Random(42)
    zones = ("shield_upper", "shield_mid", "melt_collar", "crucible_rim")
    out: list[PullerSample] = []
    for i in range(n):
        out.append(
            PullerSample(
                sample_id=f"{ingot_id}#P{i:04d}",
                ingot_id=ingot_id,
                furnace_zone=zones[i % 4],
                epoch_sec=1000.0 + i,
                seed_rpm=12.0,
                crucible_temp_k=round(1225.0 + rng.uniform(-1.5, 1.5), 6),
                pull_rate_mmh=24.0,
                melt_gap_mm=18.0,
                oxygen_ppm=round(12.4 + rng.uniform(-0.8, 0.8), 6),
                carbon_ppm=round(3.15 + rng.uniform(-0.25, 0.25), 6),
            )
        )
    return out


class TestCrucibleReduce(unittest.TestCase):
    def setUp(self) -> None:
        self.intake = PullerIntakeService()
        self.norm = DopantNormService()
        self.reducer = CrucibleReduceService(self.norm)
        self.baseline = _baseline()

    def test_five_mode_exact_equivalence_and_identical_digest(self) -> None:
        samples = _make_samples(29)
        shuffled = list(samples)
        random.Random(999).shuffle(shuffled)

        modes = [
            (samples, 1, False, 1),
            (samples, 5, False, 1),
            (samples, 29, False, 1),
            (shuffled, 4, False, 1),
            (shuffled, 6, True, 4),
        ]
        summaries = []
        for data, mb, pad, shards in modes:
            spec = IntakeWindowSpec("ING-CZ", 900.0, 2000.0, mb, pad, shards)
            frames = self.intake.slice_window(data, spec).frames
            summaries.append(self.reducer.normalize_and_reduce(frames, self.baseline, "ING-CZ"))

        ref = summaries[0]
        for other in summaries[1:]:
            self.assertEqual(other.valid_count, ref.valid_count)
            self.assertEqual(other.oxygen_mean_ppm, ref.oxygen_mean_ppm)
            self.assertEqual(other.oxygen_std_ppm, ref.oxygen_std_ppm)
            self.assertEqual(other.carbon_mean_ppm, ref.carbon_mean_ppm)
            self.assertEqual(other.temp_std_k, ref.temp_std_k)
            self.assertEqual(other.digest_sha256, ref.digest_sha256)

    def test_padded_and_sentinel_slots_have_zero_effect(self) -> None:
        clean = _make_samples(11)
        dirty = list(clean) + [
            PullerSample("ING-CZ#BAD1", "ING-CZ", "shield_mid", 1050.0, 12.0, -999.0, 24.0, 18.0, -9999.0, -9999.0, 1),
            PullerSample("ING-CZ#BAD2", "ING-CZ", "shield_mid", 1051.0, 12.0, float("nan"), 24.0, 18.0, 9999.0, 9999.0, 0),
        ]
        f_clean = self.intake.slice_window(
            clean, IntakeWindowSpec("ING-CZ", 900.0, 2000.0, 11, False, 1)
        ).frames
        f_dirty = self.intake.slice_window(
            dirty, IntakeWindowSpec("ING-CZ", 900.0, 2000.0, 6, True, 3)
        ).frames
        s_clean = self.reducer.normalize_and_reduce(f_clean, self.baseline, "ING-CZ")
        s_dirty = self.reducer.normalize_and_reduce(f_dirty, self.baseline, "ING-CZ")
        self.assertEqual(s_clean.digest_sha256, s_dirty.digest_sha256)
        self.assertGreater(s_dirty.masked_count, s_clean.masked_count)

    def test_high_offset_temperature_shifted_variance_accuracy(self) -> None:
        base = 1000000.0
        offsets = (-0.003, -0.001, 0.001, 0.003)
        samples = [
            PullerSample(f"H{i}", "ING-H", "shield_upper", 100.0 + i, 12.0, base + d, 24.0, 18.0, 12.5, 3.2)
            for i, d in enumerate(offsets)
        ]
        frames = self.intake.pack_single_frame(samples, "ING-H", 90.0, 200.0, 2, pad_to_fixed_size=False)
        summary = self.reducer.normalize_and_reduce(frames, self.baseline, "ING-H")
        expected_std = math.sqrt((0.000009 + 0.000001 + 0.000001 + 0.000009) / 4.0)
        self.assertAlmostEqual(summary.temp_std_k, expected_std, places=9)

    def test_empty_frames_return_zero_summary(self) -> None:
        summary = self.reducer.reduce_normalized_frames([], "ING-EMPTY", "rv-1")
        self.assertEqual(summary.valid_count, 0)
        self.assertEqual(summary.oxygen_mean_ppm, 0.0)
        self.assertEqual(summary.carbon_std_ppm, 0.0)
        self.assertEqual(len(summary.digest_sha256), 64)

    def test_merge_rejects_mismatched_rule_version_or_ingot(self) -> None:
        samples = _make_samples(4, "ING-A")
        f_a = self.intake.pack_single_frame(samples[:2], "ING-A", 900.0, 2000.0, 2, False)
        f_b = self.intake.pack_single_frame(samples[2:], "ING-A", 900.0, 2000.0, 2, False)
        b_v1 = self.reducer.fold_frame(self.norm.normalize_frame(f_a[0], _baseline("rv-1")))
        b_v2 = self.reducer.fold_frame(self.norm.normalize_frame(f_b[0], _baseline("rv-2")))
        with self.assertRaises(ValueError):
            self.reducer.merge_blocks([b_v1, b_v2])

    def test_merge_empty_blocks_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self.reducer.merge_blocks([])


if __name__ == "__main__":
    unittest.main()
