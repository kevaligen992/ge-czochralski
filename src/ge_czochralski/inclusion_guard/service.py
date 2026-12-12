"""Service facade enforcing inclusion drift gates, quarantine, retraction, and rollback."""

from __future__ import annotations

import threading

from ge_czochralski.crucible_reduce.contracts import ReducedShardSummary
from ge_czochralski.ingot_ledger.contracts import (
    BatchDecisionRecord,
    QuarantineRecord,
)
from ge_czochralski.ingot_ledger.service import IngotLedgerService
from ge_czochralski.thermal_accum.service import ThermalAccumService

from .contracts import (
    DriftDecision,
    GuardedCommitReport,
    RetractionOutcome,
    RollbackGuardReport,
)
from .outlier_policy import evaluate_shard_drift_stateful


class InclusionGuardService:
    """Protects ingot checkpoints against outlier shards, stale versions, and late batches."""

    def __init__(
        self,
        ledger: IngotLedgerService,
        accumulator: ThermalAccumService | None = None,
    ) -> None:
        self._ledger = ledger
        self._accumulator = accumulator or ThermalAccumService(ledger)
        # Serializes evaluate -> decide -> side-effect -> commit so concurrent
        # reports cannot interleave with each other or with a rule-version rollback.
        self._guard_lock = threading.RLock()

    def _replay_cached_decision(self, batch_id: str, cached: BatchDecisionRecord) -> GuardedCommitReport:
        """Reconstruct the original decision verbatim; accumulation never runs twice."""
        decision = DriftDecision(
            shard_id=f"{batch_id}:{cached.ingot_id}",
            status=cached.status,
            oxygen_z=cached.oxygen_z,
            carbon_z=cached.carbon_z,
            combined_z=cached.combined_z,
            z_limit=self._ledger.get_rule_version(cached.rule_version).drift_z_limit,
            applied_weight=cached.applied_weight,
            reason_code=cached.reason_code,
            shift_confirmed=bool(cached.shift_confirmed),
            drift_direction=0,
            drift_streak=0,
        )
        return GuardedCommitReport(
            batch_id=batch_id,
            ingot_id=cached.ingot_id,
            rule_version=cached.rule_version,
            decision=decision,
            committed=bool(cached.committed),
            idempotent_replay=True,
            checkpoint=self._ledger.get_checkpoint(cached.ingot_id),
        )

    def evaluate_and_commit(
        self,
        batch_id: str,
        summary: ReducedShardSummary,
        expected_revision: int | None = None,
    ) -> GuardedCommitReport:
        """Gate a reduced summary on rule version and drift before committing to checkpoints."""
        with self._guard_lock:
            # Same-batch retry: return the original decision and never re-evaluate,
            # so a moved checkpoint anchor cannot flip the verdict and isolation /
            # accumulation side effects happen exactly once.
            cached = self._ledger.get_batch_decision(batch_id)
            if cached is not None:
                return self._replay_cached_decision(batch_id, cached)

            active_rule = self._ledger.assert_active_rule_version(summary.rule_version)
            prior_ckpt = self._ledger.get_checkpoint(summary.ingot_id)
            gate_state = self._ledger.get_drift_gate_state(summary.ingot_id)
            shard_id = f"{batch_id}:{summary.ingot_id}"
            result = evaluate_shard_drift_stateful(
                shard_id, summary, active_rule, prior_ckpt, gate_state=gate_state
            )
            decision = result.decision

            if decision.status == "empty_skipped":
                # Nothing to accumulate and no gate state to persist; record the
                # decision so a retry is still a stable no-op.
                self._ledger.save_batch_decision(
                    BatchDecisionRecord(
                        batch_id=batch_id, ingot_id=summary.ingot_id,
                        rule_version=active_rule.version_id, status=decision.status,
                        reason_code=decision.reason_code, oxygen_z=decision.oxygen_z,
                        carbon_z=decision.carbon_z, combined_z=decision.combined_z,
                        applied_weight=decision.applied_weight, committed=0,
                        shift_confirmed=int(decision.shift_confirmed),
                    )
                )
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

            if result.next_state is not None:
                self._ledger.upsert_drift_gate_state(result.next_state)

            if decision.is_quarantined:
                self._ledger.save_batch_decision(
                    BatchDecisionRecord(
                        batch_id=batch_id, ingot_id=summary.ingot_id,
                        rule_version=active_rule.version_id, status=decision.status,
                        reason_code=decision.reason_code, oxygen_z=decision.oxygen_z,
                        carbon_z=decision.carbon_z, combined_z=decision.combined_z,
                        applied_weight=decision.applied_weight, committed=0,
                        shift_confirmed=int(decision.shift_confirmed),
                    )
                )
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
            self._ledger.save_batch_decision(
                BatchDecisionRecord(
                    batch_id=batch_id, ingot_id=summary.ingot_id,
                    rule_version=active_rule.version_id, status=decision.status,
                    reason_code=decision.reason_code, oxygen_z=decision.oxygen_z,
                    carbon_z=decision.carbon_z, combined_z=decision.combined_z,
                    applied_weight=decision.applied_weight, committed=1,
                    shift_confirmed=int(decision.shift_confirmed),
                )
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
        with self._guard_lock:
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
        with self._guard_lock:
            previous = self._ledger.get_active_rule_version().version_id
            active = self._ledger.rollback_rule_version(target_version, reason=reason)
            quarantines = self._ledger.list_quarantines()
            return RollbackGuardReport(
                previous_version=previous,
                active_version=active.version_id,
                reason=reason,
                quarantined_count=len(quarantines),
            )
