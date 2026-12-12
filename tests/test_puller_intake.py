"""Unit tests for puller_intake window slicing, sharding, and padding mask packing."""

from __future__ import annotations

import unittest

from ge_czochralski.puller_intake import (
    IntakeWindowSpec,
    PullerIntakeService,
    PullerSample,
)


def _sample(sample_id: str, epoch: float, ingot_id: str = "ING-01", zone: str = "shield_mid") -> PullerSample:
    return PullerSample(
        sample_id=sample_id,
        ingot_id=ingot_id,
        furnace_zone=zone,
        epoch_sec=epoch,
        seed_rpm=12.0,
        crucible_temp_k=1225.0,
        pull_rate_mmh=24.0,
        melt_gap_mm=18.0,
        oxygen_ppm=12.4,
        carbon_ppm=3.1,
    )


class TestPullerIntake(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = PullerIntakeService()

    def test_half_open_window_boundary_exact(self) -> None:
        samples = [
            _sample("S0", 99.999),
            _sample("S1", 100.0),
            _sample("S2", 150.0),
            _sample("S3", 200.0),
        ]
        spec = IntakeWindowSpec(
            ingot_id="ING-01",
            window_start=100.0,
            window_end=200.0,
            microbatch_size=4,
            pad_to_fixed_size=False,
        )
        report = self.svc.slice_window(samples, spec)
        self.assertEqual(report.in_window_count, 2)
        self.assertEqual(report.late_or_early_excluded, 2)
        kept_ids = [s.sample_id for f in report.frames for s in f.samples]
        self.assertEqual(kept_ids, ["S1", "S2"])

    def test_adjacent_windows_zero_overlap_no_double_count(self) -> None:
        samples = [_sample(f"S{i}", 100.0 + i * 10.0) for i in range(11)]
        reports = self.svc.partition_adjacent_windows(
            samples=samples,
            ingot_id="ING-01",
            boundaries=[100.0, 150.0, 200.0, 250.0],
            microbatch_size=4,
            pad_to_fixed_size=False,
        )
        all_ids = [s.sample_id for r in reports for f in r.frames for s in f.samples]
        self.assertEqual(len(all_ids), 11)
        self.assertEqual(len(set(all_ids)), 11)
        self.assertEqual([r.in_window_count for r in reports], [5, 5, 1])

    def test_padding_mask_marks_trailing_slots_inactive(self) -> None:
        samples = [_sample(f"S{i}", 100.0 + i) for i in range(5)]
        spec = IntakeWindowSpec(
            ingot_id="ING-01",
            window_start=100.0,
            window_end=200.0,
            microbatch_size=4,
            pad_to_fixed_size=True,
        )
        report = self.svc.slice_window(samples, spec)
        self.assertEqual(len(report.frames), 2)
        self.assertEqual(report.total_padded_slots, 3)
        self.assertEqual(report.frames[0].active_mask, (True, True, True, True))
        self.assertEqual(report.frames[1].active_mask, (True, False, False, False))
        self.assertTrue(all(s.is_padding for s in report.frames[1].samples[1:]))

    def test_duplicate_sample_ids_dropped_deterministically(self) -> None:
        samples = [
            _sample("S1", 110.0),
            _sample("S1", 112.0),
            _sample("S2", 115.0),
        ]
        spec = IntakeWindowSpec("ING-01", 100.0, 200.0, microbatch_size=4, pad_to_fixed_size=False)
        report = self.svc.slice_window(samples, spec)
        self.assertEqual(report.in_window_count, 2)
        self.assertEqual(report.duplicate_dropped, 1)

    def test_multishard_assignment_deterministic_and_complete(self) -> None:
        zones = ("shield_upper", "shield_mid", "melt_collar", "crucible_rim")
        samples = [_sample(f"S{i}", 100.0 + i, zone=zones[i % 4]) for i in range(17)]
        spec = IntakeWindowSpec(
            ingot_id="ING-01",
            window_start=100.0,
            window_end=200.0,
            microbatch_size=4,
            pad_to_fixed_size=True,
            shard_count=4,
        )
        r1 = self.svc.slice_window(samples, spec)
        r2 = self.svc.slice_window(list(reversed(samples)), spec)
        ids_1 = sorted(s.sample_id for f in r1.frames for s, m in zip(f.samples, f.active_mask) if m)
        ids_2 = sorted(s.sample_id for f in r2.frames for s, m in zip(f.samples, f.active_mask) if m)
        self.assertEqual(ids_1, ids_2)
        self.assertEqual(len(ids_1), 17)

    def test_invalid_window_spec_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.svc.slice_window([], IntakeWindowSpec("ING-01", 200.0, 100.0))
        with self.assertRaises(ValueError):
            self.svc.slice_window([], IntakeWindowSpec("ING-01", 100.0, 200.0, microbatch_size=0))


if __name__ == "__main__":
    unittest.main()
