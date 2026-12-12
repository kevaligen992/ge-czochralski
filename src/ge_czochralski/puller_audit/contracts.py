"""Contracts for reconciliation audits, five-mode replay, and O(N) scaling benchmarks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ModeSnapshot:
    """Summary values captured for one execution mode during equivalence replay."""

    mode: str
    valid_count: int
    masked_count: int
    oxygen_mean_ppm: float
    oxygen_std_ppm: float
    carbon_mean_ppm: float
    carbon_std_ppm: float
    temp_mean_k: float
    temp_std_k: float
    thermal_flux_mean: float
    digest_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FiveModeReplayReport:
    """Outcome of comparing single, microbatch, full-batch, shuffled, and padded multi-shard."""

    ingot_id: str
    rule_version: str
    all_digests_equal: bool
    max_oxygen_diff: float
    max_carbon_diff: float
    max_temp_diff: float
    max_flux_diff: float
    reference_digest: str
    modes: tuple[ModeSnapshot, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ingot_id": self.ingot_id,
            "rule_version": self.rule_version,
            "all_digests_equal": self.all_digests_equal,
            "max_oxygen_diff": self.max_oxygen_diff,
            "max_carbon_diff": self.max_carbon_diff,
            "max_temp_diff": self.max_temp_diff,
            "max_flux_diff": self.max_flux_diff,
            "reference_digest": self.reference_digest,
            "modes": [m.to_dict() for m in self.modes],
        }


@dataclass(frozen=True)
class ReconciliationReport:
    """Comparison between persisted ledger checkpoint and direct reference reduction."""

    ingot_id: str
    rule_version: str
    aligned: bool
    checkpoint_valid_samples: int
    reference_valid_samples: int
    oxygen_drift_ppm: float
    carbon_drift_ppm: float
    checkpoint_digest: str
    reference_digest: str
    quarantine_count: int
    retraction_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ScalingBenchReport:
    """Throughput, latency, and tracemalloc memory metrics for linear scaling verification."""

    items: int
    batch_size: int
    batches_processed: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p50_batch_ms: float
    p95_batch_ms: float
    peak_memory_kb: float
    linear_time_ratio: float
    linear_mem_ratio: float
    reference_digest: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BatchPipelineReport:
    """End-to-end diagnostic output from ingesting one puller batch."""

    batch_id: str
    ingot_id: str
    rule_version: str
    in_window_count: int
    excluded_outside_window: int
    padded_slots: int
    valid_reduced: int
    masked_slots: int
    drift_status: str
    drift_z: float
    committed: bool
    idempotent_replay: bool
    summary_digest: str
    checkpoint: dict[str, Any] | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
