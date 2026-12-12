"""Contracts for drift gating, outlier quarantine, late retraction, and rollback safety."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from ge_czochralski.ingot_ledger.contracts import IngotCheckpoint, RetractionRecord


@dataclass(frozen=True)
class DriftDecision:
    """Evaluation of cross-batch oxygen/carbon concentration deviation."""

    shard_id: str
    status: str
    oxygen_z: float
    carbon_z: float
    combined_z: float
    z_limit: float
    applied_weight: float
    reason_code: str
    shift_confirmed: bool = False
    drift_direction: int = 0
    drift_streak: int = 0

    @property
    def is_quarantined(self) -> bool:
        return self.status == "quarantined"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GuardedCommitReport:
    """Combined drift evaluation and checkpoint commit result."""

    batch_id: str
    ingot_id: str
    rule_version: str
    decision: DriftDecision
    committed: bool
    idempotent_replay: bool
    checkpoint: IngotCheckpoint | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "ingot_id": self.ingot_id,
            "rule_version": self.rule_version,
            "decision": self.decision.to_dict(),
            "committed": self.committed,
            "idempotent_replay": self.idempotent_replay,
            "checkpoint": self.checkpoint.to_dict() if self.checkpoint is not None else None,
        }


@dataclass(frozen=True)
class RetractionOutcome:
    """Result of compensating a late-arriving or faulty batch out of an ingot checkpoint."""

    retraction: RetractionRecord
    checkpoint: IngotCheckpoint

    def to_dict(self) -> dict[str, Any]:
        return {
            "retraction": self.retraction.to_dict(),
            "checkpoint": self.checkpoint.to_dict(),
        }


@dataclass(frozen=True)
class RollbackGuardReport:
    """Audit report produced when rolling back the active rule version."""

    previous_version: str
    active_version: str
    reason: str
    quarantined_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
