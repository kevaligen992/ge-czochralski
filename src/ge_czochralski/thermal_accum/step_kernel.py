"""Pure numerical kernel for thermal gradient clipping, decay scheduling, and Decimal merge."""

from __future__ import annotations

import hashlib
import math
from decimal import Decimal, localcontext

from ge_czochralski.crucible_reduce.contracts import ReducedShardSummary
from ge_czochralski.crucible_reduce.decimal_fold import safe_quantize
from ge_czochralski.ingot_ledger.contracts import IngotCheckpoint, RuleVersionRecord

from .contracts import GradientStepPlan, ThermalDecaySchedule

DECIMAL_PREC = 28


def compute_decay_schedule(rule: RuleVersionRecord, step_index: int) -> ThermalDecaySchedule:
    """Compute step-scheduled exponential decay factor bounded in (0.05, 1.0]."""
    safe_step = max(0, step_index)
    taper = 1.0 / (1.0 + 0.02 * safe_step)
    effective_alpha = max(0.05, min(1.0, rule.decay_alpha * taper))
    return ThermalDecaySchedule(
        rule_version=rule.version_id,
        base_alpha=rule.decay_alpha,
        step_index=safe_step,
        effective_alpha=effective_alpha,
        grad_clip_limit=rule.grad_clip_limit,
    )


def clip_thermal_gradient(raw_gradient: float, clip_limit: float) -> tuple[float, bool]:
    """Symmetrically clip a thermal gradient step to [-clip_limit, +clip_limit]."""
    if not math.isfinite(raw_gradient):
        return 0.0, True
    if raw_gradient > clip_limit:
        return clip_limit, True
    if raw_gradient < -clip_limit:
        return -clip_limit, True
    return raw_gradient, False


def build_gradient_plan(
    batch_id: str,
    summary: ReducedShardSummary,
    rule: RuleVersionRecord,
    prior_checkpoint: IngotCheckpoint | None,
    shard_weight: float = 1.0,
) -> GradientStepPlan:
    """Compute clipped gradient delta and detect whether a version epoch reset is required."""
    weight = max(0.0, min(1.0, shard_weight))
    version_reset = (
        prior_checkpoint is not None and prior_checkpoint.rule_version != rule.version_id
    )
    step_idx = 0 if (prior_checkpoint is None or version_reset) else prior_checkpoint.revision
    schedule = compute_decay_schedule(rule, step_idx)
    if summary.valid_count == 0 or weight == 0.0:
        raw_grad = 0.0
    else:
        oxygen_dev = (summary.oxygen_mean_ppm - rule.oxygen_scale_ref) * 0.35
        carbon_dev = (summary.carbon_mean_ppm - rule.carbon_scale_ref) * 0.45
        raw_grad = (summary.thermal_flux_mean + oxygen_dev + carbon_dev) * weight
    clipped, was_clipped = clip_thermal_gradient(raw_grad, schedule.grad_clip_limit)
    return GradientStepPlan(
        batch_id=batch_id,
        ingot_id=summary.ingot_id,
        rule_version=rule.version_id,
        raw_gradient=raw_grad,
        clipped_gradient=clipped,
        was_clipped=was_clipped,
        applied_weight=weight,
        effective_alpha=schedule.effective_alpha,
        version_epoch_reset=version_reset,
    )


def merge_checkpoint_state(
    summary: ReducedShardSummary,
    plan: GradientStepPlan,
    prior_checkpoint: IngotCheckpoint | None,
) -> tuple[IngotCheckpoint, float]:
    """Compute the next IngotCheckpoint and exact gradient delta using 28-digit Decimal."""
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        if prior_checkpoint is None or plan.version_epoch_reset:
            base_valid = 0
            base_o_sum = Decimal("0")
            base_c_sum = Decimal("0")
            base_grad = 0.0
            next_rev = 1 if prior_checkpoint is None else prior_checkpoint.revision + 1
        else:
            base_valid = prior_checkpoint.valid_samples
            base_o_sum = Decimal(prior_checkpoint.oxygen_sum_dec)
            base_c_sum = Decimal(prior_checkpoint.carbon_sum_dec)
            base_grad = prior_checkpoint.thermal_grad_accum
            next_rev = prior_checkpoint.revision + 1

        if plan.applied_weight == 0.0 or summary.valid_count == 0:
            added_valid = 0
            added_o_sum = Decimal("0")
            added_c_sum = Decimal("0")
            grad_delta = 0.0
        else:
            added_valid = summary.valid_count
            weight_dec = Decimal(str(plan.applied_weight))
            added_o_sum = Decimal(summary.oxygen_sum_dec) * weight_dec
            added_c_sum = Decimal(summary.carbon_sum_dec) * weight_dec
            grad_delta = plan.effective_alpha * plan.clipped_gradient

        total_valid = base_valid + added_valid
        total_o_sum = safe_quantize(base_o_sum + added_o_sum)
        total_c_sum = safe_quantize(base_c_sum + added_c_sum)
        if total_valid > 0:
            o_mean = float(safe_quantize(total_o_sum / Decimal(total_valid)))
            c_mean = float(safe_quantize(total_c_sum / Decimal(total_valid)))
        else:
            o_mean = 0.0
            c_mean = 0.0
        next_grad = round(base_grad + grad_delta, 10)
        digest_input = (
            f"{summary.ingot_id}|{plan.rule_version}|{total_valid}|"
            f"{total_o_sum}|{total_c_sum}|{next_grad:.10f}"
        )
        digest = hashlib.sha256(digest_input.encode("utf-8")).hexdigest()
        checkpoint = IngotCheckpoint(
            ingot_id=summary.ingot_id,
            rule_version=plan.rule_version,
            revision=next_rev,
            valid_samples=total_valid,
            oxygen_mean_ppm=o_mean,
            carbon_mean_ppm=c_mean,
            oxygen_sum_dec=str(total_o_sum),
            carbon_sum_dec=str(total_c_sum),
            thermal_grad_accum=next_grad,
            digest_sha256=digest,
            updated_batch_id=plan.batch_id,
        )
        return checkpoint, grad_delta
