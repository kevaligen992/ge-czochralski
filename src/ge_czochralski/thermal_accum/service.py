"""Service facade for version-isolated thermal gradient accumulation and checkpointing."""

from __future__ import annotations

from decimal import Decimal

from ge_czochralski.crucible_reduce.contracts import ReducedShardSummary
from ge_czochralski.crucible_reduce.service import CrucibleReduceService
from ge_czochralski.ingot_ledger.contracts import (
    BatchCommitRecord,
    IngotCheckpoint,
    StaleRuleVersionError,
)
from ge_czochralski.ingot_ledger.service import IngotLedgerService

from .contracts import AccumulationResult
from .step_kernel import build_gradient_plan, merge_checkpoint_state


class ThermalAccumService:
    """Applies clipped thermal gradient steps with optimistic locks and version isolation."""

    def __init__(
        self,
        ledger: IngotLedgerService,
        reducer: CrucibleReduceService | None = None,
    ) -> None:
        self._ledger = ledger
        self._reducer = reducer or CrucibleReduceService()

    def apply_summary_step(
        self,
        batch_id: str,
        summary: ReducedShardSummary,
        shard_weight: float = 1.0,
        expected_revision: int | None = None,
    ) -> AccumulationResult:
        """Validate active rule version, clip gradient, and commit checkpoint atomically."""
        active_rule = self._ledger.assert_active_rule_version(summary.rule_version)
        existing_batch = self._ledger.get_committed_batch(batch_id)
        prior_ckpt = self._ledger.get_checkpoint(summary.ingot_id)
        if existing_batch is not None:
            if existing_batch.rule_version != active_rule.version_id:
                raise StaleRuleVersionError(
                    f"Committed batch {batch_id} belongs to stale version {existing_batch.rule_version}"
                )
            plan = build_gradient_plan(batch_id, summary, active_rule, prior_ckpt, shard_weight)
            assert prior_ckpt is not None
            return AccumulationResult(
                batch_id=batch_id,
                ingot_id=summary.ingot_id,
                rule_version=active_rule.version_id,
                idempotent_replay=True,
                plan=plan,
                checkpoint=prior_ckpt,
            )

        plan = build_gradient_plan(batch_id, summary, active_rule, prior_ckpt, shard_weight)
        candidate_ckpt, grad_delta = merge_checkpoint_state(summary, plan, prior_ckpt)
        exp_rev = (
            expected_revision
            if expected_revision is not None
            else (0 if prior_ckpt is None else prior_ckpt.revision)
        )
        weight_dec = Decimal(str(plan.applied_weight))
        batch_record = BatchCommitRecord(
            batch_id=batch_id,
            ingot_id=summary.ingot_id,
            rule_version=active_rule.version_id,
            valid_count=summary.valid_count if plan.applied_weight > 0.0 else 0,
            oxygen_sum_dec=str(Decimal(summary.oxygen_sum_dec) * weight_dec),
            carbon_sum_dec=str(Decimal(summary.carbon_sum_dec) * weight_dec),
            thermal_grad_delta=grad_delta,
            digest_sha256=summary.digest_sha256,
            retracted=False,
        )
        saved_ckpt, replayed = self._ledger.commit_batch_checkpoint(
            batch=batch_record,
            checkpoint=candidate_ckpt,
            expected_revision=exp_rev,
        )
        return AccumulationResult(
            batch_id=batch_id,
            ingot_id=summary.ingot_id,
            rule_version=active_rule.version_id,
            idempotent_replay=replayed,
            plan=plan,
            checkpoint=saved_ckpt,
        )

    def current_checkpoint(self, ingot_id: str) -> IngotCheckpoint | None:
        """Read current persisted checkpoint for an ingot."""
        return self._ledger.get_checkpoint(ingot_id)
