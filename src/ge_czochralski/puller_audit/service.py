"""Service facade orchestrating end-to-end batch alignment, 5-mode replay, and O(N) bench."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Any, Sequence

from ge_czochralski.crucible_reduce.service import CrucibleReduceService
from ge_czochralski.dopant_norm.service import DopantNormService
from ge_czochralski.inclusion_guard.service import InclusionGuardService
from ge_czochralski.ingot_ledger.contracts import RuleVersionRecord
from ge_czochralski.ingot_ledger.service import IngotLedgerService
from ge_czochralski.puller_intake.contracts import IntakeWindowSpec, PullerSample
from ge_czochralski.puller_intake.service import PullerIntakeService
from ge_czochralski.thermal_accum.service import ThermalAccumService

from .contracts import (
    BatchPipelineReport,
    FiveModeReplayReport,
    ModeSnapshot,
    ReconciliationReport,
    ScalingBenchReport,
)

FURNACE_ZONES: tuple[str, ...] = ("shield_upper", "shield_mid", "melt_collar", "crucible_rim")


class PullerAuditService:
    """Coordinates intake, normalization, reduction, guarded commit, replay, and benchmarks."""

    def __init__(self, ledger: IngotLedgerService | None = None) -> None:
        self._ledger = ledger or IngotLedgerService(":memory:")
        self._intake = PullerIntakeService()
        self._norm = DopantNormService()
        self._reducer = CrucibleReduceService(self._norm)
        self._accum = ThermalAccumService(self._ledger, self._reducer)
        self._guard = InclusionGuardService(self._ledger, self._accum)

    @property
    def ledger(self) -> IngotLedgerService:
        return self._ledger

    @property
    def guard(self) -> InclusionGuardService:
        return self._guard

    def generate_synthetic_puller_run(
        self, ingot_id: str, count: int, start_epoch: float = 1000.0,
        step_sec: float = 1.5, seed: int = 1701, inject_sentinels: int = 0,
    ) -> list[PullerSample]:
        """Generate realistic Ge Czochralski thermal-shield sampling telemetry."""
        rng = random.Random(seed)
        samples: list[PullerSample] = []
        for idx in range(count):
            phase = idx * 0.13
            samples.append(
                PullerSample(
                    sample_id=f"{ingot_id}#S{idx:05d}",
                    ingot_id=ingot_id,
                    furnace_zone=FURNACE_ZONES[idx % len(FURNACE_ZONES)],
                    epoch_sec=start_epoch + idx * step_sec,
                    seed_rpm=round(12.0 + 0.3 * math.cos(phase * 0.6), 4),
                    crucible_temp_k=round(1225.0 + 0.85 * math.sin(phase * 0.5) + rng.uniform(-0.2, 0.2), 6),
                    pull_rate_mmh=round(23.5 + 0.6 * math.cos(phase * 0.3), 4),
                    melt_gap_mm=round(18.0 + 0.25 * math.sin(phase * 0.4), 4),
                    oxygen_ppm=round(12.45 + 0.42 * math.sin(phase) + rng.uniform(-0.18, 0.18), 6),
                    carbon_ppm=round(3.18 + 0.14 * math.cos(phase * 0.7) + rng.uniform(-0.07, 0.07), 6),
                )
            )
        for s_idx in range(inject_sentinels):
            bad_t = -999.0 if s_idx % 2 == 0 else float("nan")
            samples.append(
                PullerSample(
                    f"{ingot_id}#SENTINEL{s_idx:03d}", ingot_id, "crucible_rim",
                    start_epoch + (s_idx + 1) * step_sec, 12.0, bad_t, 24.0, 18.0, -9999.0, -9999.0, 1,
                )
            )
        return samples

    def execute_pipeline_batch(
        self, batch_id: str, ingot_id: str, samples: Sequence[PullerSample],
        window_start: float, window_end: float, microbatch_size: int = 8,
        shard_count: int = 2, rule_version: str | None = None,
    ) -> BatchPipelineReport:
        """Run full intake -> norm -> reduce -> drift guard -> ledger commit pipeline."""
        target_ver = rule_version or self._ledger.get_active_rule_version().version_id
        rule = self._ledger.assert_active_rule_version(target_ver)
        spec = IntakeWindowSpec(ingot_id, window_start, window_end, microbatch_size, True, shard_count)
        sliced = self._intake.slice_window(samples, spec)
        summary = self._reducer.normalize_and_reduce(sliced.frames, self._norm.baseline_from_rule(rule), ingot_id)
        guarded = self._guard.evaluate_and_commit(batch_id=batch_id, summary=summary)
        return BatchPipelineReport(
            batch_id=batch_id, ingot_id=ingot_id, rule_version=rule.version_id,
            in_window_count=sliced.in_window_count, excluded_outside_window=sliced.late_or_early_excluded,
            padded_slots=sliced.total_padded_slots, valid_reduced=summary.valid_count,
            masked_slots=summary.masked_count, drift_status=guarded.decision.status,
            drift_z=guarded.decision.combined_z, committed=guarded.committed,
            idempotent_replay=guarded.idempotent_replay, summary_digest=summary.digest_sha256,
            checkpoint=guarded.checkpoint.to_dict() if guarded.checkpoint is not None else None,
        )

    def _run_mode(
        self, mode: str, samples: Sequence[PullerSample], ingot_id: str, rule: RuleVersionRecord,
        w_start: float, w_end: float, mb_size: int, pad: bool, shards: int,
    ) -> ModeSnapshot:
        spec = IntakeWindowSpec(ingot_id, w_start, w_end, max(1, mb_size), pad, shards)
        sliced = self._intake.slice_window(samples, spec)
        s = self._reducer.normalize_and_reduce(sliced.frames, self._norm.baseline_from_rule(rule), ingot_id)
        return ModeSnapshot(
            mode, s.valid_count, s.masked_count, s.oxygen_mean_ppm, s.oxygen_std_ppm,
            s.carbon_mean_ppm, s.carbon_std_ppm, s.temp_mean_k, s.temp_std_k,
            s.thermal_flux_mean, s.digest_sha256,
        )

    def run_five_mode_equivalence(
        self, ingot_id: str, samples: Sequence[PullerSample],
        window_start: float, window_end: float, microbatch_size: int = 7, shuffle_seed: int = 2026,
    ) -> FiveModeReplayReport:
        """Verify bit-identical alignment across single, microbatch, full, shuffled, and padded."""
        rule = self._ledger.get_active_rule_version()
        shuffled = list(samples)
        random.Random(shuffle_seed).shuffle(shuffled)
        snapshots = (
            self._run_mode("single", samples, ingot_id, rule, window_start, window_end, 1, False, 1),
            self._run_mode("microbatch", samples, ingot_id, rule, window_start, window_end, microbatch_size, False, 1),
            self._run_mode("full_batch", samples, ingot_id, rule, window_start, window_end, max(1, len(samples)), False, 1),
            self._run_mode("shuffled", shuffled, ingot_id, rule, window_start, window_end, 4, False, 1),
            self._run_mode("padded_multishard", shuffled, ingot_id, rule, window_start, window_end, 6, True, 4),
        )
        ref = snapshots[0]
        return FiveModeReplayReport(
            ingot_id=ingot_id, rule_version=rule.version_id,
            all_digests_equal=all(m.digest_sha256 == ref.digest_sha256 for m in snapshots[1:]),
            max_oxygen_diff=max(abs(m.oxygen_mean_ppm - ref.oxygen_mean_ppm) for m in snapshots),
            max_carbon_diff=max(abs(m.carbon_mean_ppm - ref.carbon_mean_ppm) for m in snapshots),
            max_temp_diff=max(abs(m.temp_mean_k - ref.temp_mean_k) for m in snapshots),
            max_flux_diff=max(abs(m.thermal_flux_mean - ref.thermal_flux_mean) for m in snapshots),
            reference_digest=ref.digest_sha256, modes=snapshots,
        )

    def verify_out_of_order_batch_equivalence(
        self,
        ingot_id: str,
        samples: Sequence[PullerSample],
        window_start: float,
        window_end: float,
        microbatch_size: int = 6,
        batch_split: int = 2,
    ) -> dict[str, Any]:
        """Commit disjoint shard batches in two different orders and compare ledgers.

        Proves that out-of-order microbatch commits accumulate to exactly the same
        whole-furnace checkpoint as in-order commits (means are order-independent
        Decimal weighted sums), so shift reconciliation stays consistent regardless
        of arrival order.
        """
        ordered = list(samples)
        midpoint = max(1, len(ordered) // batch_split)
        first_half, second_half = ordered[:midpoint], ordered[midpoint:]

        def _run_ledger(order_tag: str, parts: Sequence[Sequence[PullerSample]]) -> dict[str, Any]:
            ledger = IngotLedgerService(":memory:")
            try:
                audit = PullerAuditService(ledger=ledger)
                for part_idx, part in enumerate(parts):
                    audit.execute_pipeline_batch(
                        batch_id=f"{order_tag}-b{part_idx}",
                        ingot_id=ingot_id,
                        samples=part,
                        window_start=window_start,
                        window_end=window_end,
                        microbatch_size=microbatch_size,
                    )
                ckpt = ledger.get_checkpoint(ingot_id)
                assert ckpt is not None
                return {
                    "valid_samples": ckpt.valid_samples,
                    "oxygen_sum_dec": ckpt.oxygen_sum_dec,
                    "carbon_sum_dec": ckpt.carbon_sum_dec,
                    "oxygen_mean_ppm": ckpt.oxygen_mean_ppm,
                    "carbon_mean_ppm": ckpt.carbon_mean_ppm,
                    "digest_sha256": ckpt.digest_sha256,
                    "revision": ckpt.revision,
                }
            finally:
                ledger.close()

        in_order = _run_ledger("inorder", (first_half, second_half))
        reversed_order = _run_ledger("reversed", (second_half, first_half))
        equivalent = (
            in_order["valid_samples"] == reversed_order["valid_samples"]
            and in_order["oxygen_sum_dec"] == reversed_order["oxygen_sum_dec"]
            and in_order["carbon_sum_dec"] == reversed_order["carbon_sum_dec"]
            and in_order["oxygen_mean_ppm"] == reversed_order["oxygen_mean_ppm"]
            and in_order["carbon_mean_ppm"] == reversed_order["carbon_mean_ppm"]
        )
        return {
            "ingot_id": ingot_id,
            "in_order": in_order,
            "reversed_order": reversed_order,
            "equivalent": equivalent,
        }

    def reconcile_ingot_checkpoint(
        self, ingot_id: str, reference_samples: Sequence[PullerSample], window_start: float, window_end: float
    ) -> ReconciliationReport:
        """Compare persisted ingot checkpoint against a fresh exact reference reduction."""
        rule = self._ledger.get_active_rule_version()
        spec = IntakeWindowSpec(ingot_id, window_start, window_end, max(1, len(reference_samples)), False, 1)
        ref = self._reducer.normalize_and_reduce(
            self._intake.slice_window(reference_samples, spec).frames, self._norm.baseline_from_rule(rule), ingot_id
        )
        ckpt = self._ledger.get_checkpoint(ingot_id)
        q_cnt = len(self._ledger.list_quarantines(ingot_id))
        r_cnt = len(self._ledger.list_retractions(ingot_id))
        if ckpt is None:
            return ReconciliationReport(
                ingot_id, rule.version_id, ref.valid_count == 0, 0, ref.valid_count,
                ref.oxygen_mean_ppm, ref.carbon_mean_ppm, "", ref.digest_sha256, q_cnt, r_cnt,
            )
        o_drift = abs(ckpt.oxygen_mean_ppm - ref.oxygen_mean_ppm)
        c_drift = abs(ckpt.carbon_mean_ppm - ref.carbon_mean_ppm)
        aligned = ckpt.valid_samples == ref.valid_count and o_drift <= 1e-9 and c_drift <= 1e-9
        return ReconciliationReport(
            ingot_id, ckpt.rule_version, aligned, ckpt.valid_samples, ref.valid_count,
            round(o_drift, 12), round(c_drift, 12), ckpt.digest_sha256, ref.digest_sha256, q_cnt, r_cnt,
        )

    def _measure_stream_pass(
        self, items: int, batch_size: int, extreme_every: int = 0
    ) -> tuple[float, float, list[float], str]:
        ingot_id = f"BENCH-{items}"
        rule = self._ledger.get_active_rule_version()
        baseline = self._norm.baseline_from_rule(rule)
        samples = self.generate_synthetic_puller_run(ingot_id, items, start_epoch=0.0, step_sec=1.0)
        if extreme_every and extreme_every > 0:
            # Mix finite but physically absurd magnitudes into the stream to prove
            # the Decimal saturation path keeps runtime and memory bounded.
            for idx in range(0, len(samples), extreme_every):
                samples[idx] = PullerSample(
                    sample_id=samples[idx].sample_id,
                    ingot_id=ingot_id,
                    furnace_zone=samples[idx].furnace_zone,
                    epoch_sec=samples[idx].epoch_sec,
                    seed_rpm=12.0,
                    crucible_temp_k=1225.0,
                    pull_rate_mmh=24.0,
                    melt_gap_mm=18.0,
                    oxygen_ppm=1e20,
                    carbon_ppm=1e16,
                    sensor_flag=0,
                )
        latencies: list[float] = []
        blocks = []
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()
        t_start = time.perf_counter()
        for offset in range(0, len(samples), batch_size):
            t0 = time.perf_counter()
            spec = IntakeWindowSpec(ingot_id, 0.0, float(items + 10), batch_size, True, 1)
            normed = self._norm.normalize_frames(self._intake.slice_window(samples[offset : offset + batch_size], spec).frames, baseline)
            blocks.extend(self._reducer.fold_frame(nf) for nf in normed)
            latencies.append((time.perf_counter() - t0) * 1000.0)
        merged = self._reducer.merge_blocks(blocks)
        total_ms = (time.perf_counter() - t_start) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()
        return total_ms, peak_bytes / 1024.0, latencies, merged.canonical_key_xor

    def run_scaling_benchmark(self, items: int = 1000, batch_size: int = 32) -> ScalingBenchReport:
        """Benchmark throughput, P95 latency, peak memory, and O(N) scaling ratios."""
        safe_items, safe_batch = max(64, items), max(1, batch_size)
        small_ms, small_kb, _, _ = self._measure_stream_pass(max(32, safe_items // 4), safe_batch)
        full_ms, full_kb, latencies, digest = self._measure_stream_pass(safe_items, safe_batch)
        return self._build_scaling_report(safe_items, safe_batch, small_ms, small_kb, full_ms, full_kb, latencies, digest)

    def run_extreme_value_benchmark(
        self, items: int = 1000, batch_size: int = 32, extreme_every: int = 25
    ) -> ScalingBenchReport:
        """Same O(N) bench but with extreme bad magnitudes mixed into the stream."""
        safe_items, safe_batch = max(64, items), max(1, batch_size)
        small_ms, small_kb, _, _ = self._measure_stream_pass(
            max(32, safe_items // 4), safe_batch, extreme_every=extreme_every
        )
        full_ms, full_kb, latencies, digest = self._measure_stream_pass(
            safe_items, safe_batch, extreme_every=extreme_every
        )
        return self._build_scaling_report(safe_items, safe_batch, small_ms, small_kb, full_ms, full_kb, latencies, digest)

    @staticmethod
    def _build_scaling_report(
        items: int, batch_size: int, small_ms: float, small_kb: float,
        full_ms: float, full_kb: float, latencies: list[float], digest: str,
    ) -> ScalingBenchReport:
        sorted_lat = sorted(latencies)
        p50 = sorted_lat[len(sorted_lat) // 2] if sorted_lat else 0.0
        p95 = sorted_lat[min(len(sorted_lat) - 1, int(math.ceil(len(sorted_lat) * 0.95)) - 1)] if sorted_lat else 0.0
        return ScalingBenchReport(
            items=items, batch_size=batch_size, batches_processed=len(latencies),
            elapsed_ms=round(full_ms, 3),
            throughput_items_per_sec=round(items / (full_ms / 1000.0), 2) if full_ms > 0 else 0.0,
            p50_batch_ms=round(p50, 4), p95_batch_ms=round(p95, 4), peak_memory_kb=round(full_kb, 2),
            linear_time_ratio=round(full_ms / small_ms, 3) if small_ms > 0 else 1.0,
            linear_mem_ratio=round(full_kb / small_kb, 3) if small_kb > 0 else 1.0,
            reference_digest=digest,
        )
