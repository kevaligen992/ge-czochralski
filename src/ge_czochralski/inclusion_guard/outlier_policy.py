"""Outlier z-score policy and cross-batch oxygen/carbon drift classification kernel."""

from __future__ import annotations

import math

from ge_czochralski.crucible_reduce.contracts import ReducedShardSummary
from ge_czochralski.ingot_ledger.contracts import IngotCheckpoint, RuleVersionRecord

from .contracts import DriftDecision

BASE_OXYGEN_SIGMA: float = 1.2
BASE_CARBON_SIGMA: float = 0.45
SOFT_DOWNWEIGHT_FACTOR: float = 0.2


def compute_channel_z(observed: float, anchor: float, sigma_floor: float, observed_std: float) -> float:
    """Compute bounded deviation z-score relative to an anchor and dispersion floor."""
    denom = max(sigma_floor, observed_std)
    if not math.isfinite(observed) or not math.isfinite(anchor):
        return 999.0
    return abs(observed - anchor) / denom


def evaluate_shard_drift(
    shard_id: str,
    summary: ReducedShardSummary,
    rule: RuleVersionRecord,
    checkpoint: IngotCheckpoint | None,
    hard_quarantine_multiplier: float = 1.35,
) -> DriftDecision:
    """Classify a reduced furnace shard as accepted, downweighted, or quarantined."""
    if summary.valid_count == 0:
        return DriftDecision(
            shard_id=shard_id,
            status="empty_skipped",
            oxygen_z=0.0,
            carbon_z=0.0,
            combined_z=0.0,
            z_limit=rule.drift_z_limit,
            applied_weight=0.0,
            reason_code="no_valid_samples",
        )

    use_ckpt = (
        checkpoint is not None
        and checkpoint.valid_samples > 0
        and checkpoint.rule_version == rule.version_id
    )
    o_anchor = checkpoint.oxygen_mean_ppm if use_ckpt else rule.oxygen_scale_ref
    c_anchor = checkpoint.carbon_mean_ppm if use_ckpt else rule.carbon_scale_ref

    o_z = compute_channel_z(
        summary.oxygen_mean_ppm, o_anchor, BASE_OXYGEN_SIGMA, summary.oxygen_std_ppm
    )
    c_z = compute_channel_z(
        summary.carbon_mean_ppm, c_anchor, BASE_CARBON_SIGMA, summary.carbon_std_ppm
    )
    combined_z = math.hypot(o_z, c_z)
    hard_limit = rule.drift_z_limit * hard_quarantine_multiplier

    if combined_z > hard_limit:
        return DriftDecision(
            shard_id=shard_id,
            status="quarantined",
            oxygen_z=round(o_z, 6),
            carbon_z=round(c_z, 6),
            combined_z=round(combined_z, 6),
            z_limit=rule.drift_z_limit,
            applied_weight=0.0,
            reason_code="severe_inclusion_drift",
        )
    if combined_z > rule.drift_z_limit:
        return DriftDecision(
            shard_id=shard_id,
            status="downweighted",
            oxygen_z=round(o_z, 6),
            carbon_z=round(c_z, 6),
            combined_z=round(combined_z, 6),
            z_limit=rule.drift_z_limit,
            applied_weight=SOFT_DOWNWEIGHT_FACTOR,
            reason_code="moderate_inclusion_drift",
        )
    return DriftDecision(
        shard_id=shard_id,
        status="accepted",
        oxygen_z=round(o_z, 6),
        carbon_z=round(c_z, 6),
        combined_z=round(combined_z, 6),
        z_limit=rule.drift_z_limit,
        applied_weight=1.0,
        reason_code="within_tolerance",
    )
