"""Contracts for thermal gradient accumulation, clipping, and versioned decay schedules."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from ge_czochralski.ingot_ledger.contracts import IngotCheckpoint


@dataclass(frozen=True)
class ThermalDecaySchedule:
    """Versioned decay and gradient clipping parameters for pulling steps."""

    rule_version: str
    base_alpha: float
    step_index: int
    effective_alpha: float
    grad_clip_limit: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GradientStepPlan:
    """Planned clipped gradient delta before writing to the ingot ledger."""

    batch_id: str
    ingot_id: str
    rule_version: str
    raw_gradient: float
    clipped_gradient: float
    was_clipped: bool
    applied_weight: float
    effective_alpha: float
    version_epoch_reset: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AccumulationResult:
    """Outcome of committing an aligned reduction summary into an ingot checkpoint."""

    batch_id: str
    ingot_id: str
    rule_version: str
    idempotent_replay: bool
    plan: GradientStepPlan
    checkpoint: IngotCheckpoint

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "ingot_id": self.ingot_id,
            "rule_version": self.rule_version,
            "idempotent_replay": self.idempotent_replay,
            "plan": self.plan.to_dict(),
            "checkpoint": self.checkpoint.to_dict(),
        }
