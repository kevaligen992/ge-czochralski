"""Service facade enforcing inclusion drift gates, quarantine, retraction, and rollback."""

from __future__ import annotations

from ge_czochralski.crucible_reduce.contracts import ReducedShardSummary
from ge_czochralski.ingot_ledger.contracts import QuarantineRecord
from ge_czochralski.ingot_ledger.service import IngotLedgerService
from ge_czochralski.thermal_accum.service import ThermalAccumService

from .contracts import (
    GuardedCommitReport,
    RetractionOutcome,
    RollbackGuardReport,
)
from .outlier_policy import evaluate_shard_drift


class InclusionGuardService:
    """Protects ingot checkpoints against outlier shards, stale versions, and late batches."""

    def __init__(
        self,
        ledger: IngotLedgerService,
        accumulator: ThermalAccumService | None = None,
    ) -> None:
        self._ledger = ledger
        self._accumulator = accumulator or ThermalAccumService(ledger)

    def evaluate_and_commit(
        self,
        batch_id: str,
        summary: ReducedShardSummary,
        expected_revision: int | None = None,
    ) -> GuardedCommitReport:
        """Gate a reduced summary on rule version and drift before committing to checkpoints."""
        active_rule = self._ledger.assert_active_rule_version(summary.rule_version)
        prior_ckpt = self._ledger.get_checkpoint(summary.ingot_id)
        shard_id = f"{batch_id}:{summary.ingot_id}"
        decision = evaluate_shard_drift(shard_id, summary, active_rule, prior_ckpt)

        if decision.status == "empty_skipped":
            return GuardedCommitReport(
                batch_id=batch_id,
                ingot_id=summary.ingot_id,
                rule_version=active_rule.version_id,
                decision=decision,
                committed=False,
                idempotent_replay=False,
                checkpoint=prior_ckpt,
            )

        if decision.status in ("quarantined", "downweighted"):
            self._ledger.record_quarantine(
                QuarantineRecord(
                    shard_id=shard_id,
                    batch_id=batch_id,
                    ingot_id=summary.ingot_id,
                    rule_version=active_rule.version_id,
                    reason_code=decision.reason_code,
                    z_score=decision.combined_z,
                    applied_weight=decision.applied_weight,
                )
            )

        if decision.is_quarantined:
            return GuardedCommitReport(
                batch_id=batch_id,
                ingot_id=summary.ingot_id,
                rule_version=active_rule.version_id,
                decision=decision,
                committed=False,
                idempotent_replay=False,
                checkpoint=prior_ckpt,
            )

        accum = self._accumulator.apply_summary_step(
            batch_id=batch_id,
            summary=summary,
            shard_weight=decision.applied_weight,
            expected_revision=expected_revision,
        )
        return GuardedCommitReport(
            batch_id=batch_id,
            ingot_id=summary.ingot_id,
            rule_version=active_rule.version_id,
            decision=decision,
            committed=True,
            idempotent_replay=accum.idempotent_replay,
            checkpoint=accum.checkpoint,
        )

    def retract_late_batch(
        self,
        retraction_id: str,
        batch_id: str,
        reason: str = "late_window_arrival",
    ) -> RetractionOutcome:
        """Compensate a previously committed late batch out of the ingot checkpoint."""
        record, updated_ckpt = self._ledger.retract_committed_batch(
            retraction_id=retraction_id,
            batch_id=batch_id,
            reason=reason,
        )
        return RetractionOutcome(retraction=record, checkpoint=updated_ckpt)

    def rollback_rule_version(
        self,
        target_version: str,
        reason: str = "drift_guard_rollback",
    ) -> RollbackGuardReport:
        """Rollback active rule version so stale-version batches are strictly blocked."""
        previous = self._ledger.get_active_rule_version().version_id
        active = self._ledger.rollback_rule_version(target_version, reason=reason)
        quarantines = self._ledger.list_quarantines()
        return RollbackGuardReport(
            previous_version=previous,
            active_version=active.version_id,
            reason=reason,
            quarantined_count=len(quarantines),
        )
