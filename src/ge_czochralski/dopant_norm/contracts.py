"""Contracts for dopant concentration normalization and sentinel masking."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ScalingBaseline:
    """Batch-size-invariant scaling anchor derived from an active rule version."""

    rule_version: str
    oxygen_ref: float
    oxygen_span: float
    carbon_ref: float
    carbon_span: float
    temp_ref: float
    temp_span: float
    zero_var_eps: float = 1e-9

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class NormalizedPoint:
    """Single aligned sensor reading after sentinel masking and log-domain scaling."""

    sample_id: str
    ingot_id: str
    furnace_zone: str
    epoch_sec: float
    valid: bool
    mask_reason: str
    oxygen_ppm: float
    carbon_ppm: float
    crucible_temp_k: float
    scaled_oxygen: float
    scaled_carbon: float
    scaled_temp: float
    log_oc_ratio: float
    thermal_flux_index: float
    zero_var_guarded: bool = False

    def canonical_key(self) -> tuple[str, str]:
        return (self.ingot_id, self.sample_id)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ScalingDiagnostics:
    """Diagnostic counters produced while normalizing a microbatch frame."""

    total_slots: int
    valid_slots: int
    padded_masked: int
    sentinel_masked: int
    zero_var_guarded_fields: tuple[str, ...]
    clamped_log_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class NormalizedFrame:
    """Normalized microbatch frame tagged with its governing rule version."""

    frame_id: str
    ingot_id: str
    shard_index: int
    rule_version: str
    points: tuple[NormalizedPoint, ...]
    diagnostics: ScalingDiagnostics

    @property
    def valid_points(self) -> tuple[NormalizedPoint, ...]:
        return tuple(p for p in self.points if p.valid)
