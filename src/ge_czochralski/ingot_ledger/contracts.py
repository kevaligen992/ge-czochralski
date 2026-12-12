"""Contracts and domain exceptions for the ingot SQLite WAL ledger."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


class LedgerError(Exception):
    """Base error raised by ledger storage operations."""


class OptimisticLockError(LedgerError):
    """Raised when an ingot checkpoint update encounters a stale revision."""


class StaleRuleVersionError(LedgerError):
    """Raised when a batch or accumulator references a non-active rule version."""


@dataclass(frozen=True)
class RuleVersionRecord:
    """Versioned scaling, clipping, and drift-gate configuration."""

    version_id: str
    status: str
    oxygen_scale_ref: float
    carbon_scale_ref: float
    temp_scale_ref: float
    decay_alpha: float
    grad_clip_limit: float
    drift_z_limit: float
    created_seq: int = 0
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class IngotCheckpoint:
    """Persisted numerical alignment checkpoint for a single germanium ingot."""

    ingot_id: str
    rule_version: str
    revision: int
    valid_samples: int
    oxygen_mean_ppm: float
    carbon_mean_ppm: float
    oxygen_sum_dec: str
    carbon_sum_dec: str
    thermal_grad_accum: float
    digest_sha256: str
    updated_batch_id: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BatchCommitRecord:
    """Idempotent record of a committed or retracted microbatch."""

    batch_id: str
    ingot_id: str
    rule_version: str
    valid_count: int
    oxygen_sum_dec: str
    carbon_sum_dec: str
    thermal_grad_delta: float
    digest_sha256: str
    retracted: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class QuarantineRecord:
    """Record of an outlier furnace shard isolated from normal accumulation."""

    shard_id: str
    batch_id: str
    ingot_id: str
    rule_version: str
    reason_code: str
    z_score: float
    applied_weight: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RetractionRecord:
    """Record of a late-arriving or invalidated batch compensated out of state."""

    retraction_id: str
    batch_id: str
    ingot_id: str
    reason: str
    removed_samples: int
    resulting_revision: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DriftGateState:
    """Per-ingot adaptive drift gate tracking consecutive same-direction excursions.

    ``direction`` is +1 / -1 / 0 for the most recent oxygen/carbon excursion sign,
    ``streak`` counts consecutive same-direction excursions, and the adaptive anchors
    are only moved once the streak confirms a sustained process shift rather than a
    single transient bad shard.
    """

    ingot_id: str
    rule_version: str
    direction: int
    streak: int
    oxygen_anchor: float
    carbon_anchor: float
    updated_batch_id: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BatchDecisionRecord:
    """Idempotency record of the original drift decision for a batch, returned unchanged on retry."""

    batch_id: str
    ingot_id: str
    rule_version: str
    status: str
    reason_code: str
    oxygen_z: float
    carbon_z: float
    combined_z: float
    applied_weight: float
    committed: int
    shift_confirmed: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
