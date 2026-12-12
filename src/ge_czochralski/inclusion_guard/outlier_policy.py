"""Outlier z-score policy and stateful cross-batch oxygen/carbon drift classification.

The drift gate is deliberately stateful: a single severe excursion is always
hard-quarantined (a bad furnace shard must never be silently accepted), while a
*sustained same-direction* moderate excursion represents a real process shift.
Only after ``SHIFT_CONFIRM_STREAK`` consecutive same-direction moderate shards do
we move the adaptive anchor and accept at full weight — this is the balance between
"keep using the stale baseline and perpetually reject good crystals" and
"accept the shift too early and let a bad shard through".
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ge_czochralski.crucible_reduce.contracts import ReducedShardSummary
from ge_czochralski.ingot_ledger.contracts import DriftGateState, IngotCheckpoint, RuleVersionRecord

from .contracts import DriftDecision

BASE_OXYGEN_SIGMA: float = 1.2
BASE_CARBON_SIGMA: float = 0.45
SOFT_DOWNWEIGHT_FACTOR: float = 0.2
# Number of consecutive same-direction moderate excursions required to confirm a
# genuine persistent process shift and re-anchor the drift gate.
SHIFT_CONFIRM_STREAK: int = 3


@dataclass(frozen=True)
class StatefulDriftResult:
    """Decision plus the next persisted drift-gate state."""

    decision: DriftDecision
    next_state: DriftGateState | None


def compute_channel_z(observed: float, anchor: float, sigma_floor: float, observed_std: float) -> float:
    """Compute bounded deviation z-score relative to an anchor and dispersion floor."""
    denom = max(sigma_floor, observed_std)
    if not math.isfinite(observed) or not math.isfinite(anchor):
        return 999.0
    return abs(observed - anchor) / denom


def _excursion_direction(o_dev: float, c_dev: float, o_z: float, c_z: float) -> int:
    """Sign of the dominant oxygen/carbon excursion (+1 upward, -1 downward)."""
    if o_z >= c_z:
        return 1 if o_dev >= 0.0 else -1
    return 1 if c_dev >= 0.0 else -1


def _decision(
    shard_id: str, status: str, o_z: float, c_z: float, combined_z: float,
    rule: RuleVersionRecord, weight: float, reason: str,
    direction: int, streak: int, shift_confirmed: bool,
) -> DriftDecision:
    return DriftDecision(
        shard_id=shard_id,
        status=status,
        oxygen_z=round(o_z, 6),
        carbon_z=round(c_z, 6),
        combined_z=round(combined_z, 6),
        z_limit=rule.drift_z_limit,
        applied_weight=weight,
        reason_code=reason,
        shift_confirmed=shift_confirmed,
        drift_direction=direction,
        drift_streak=streak,
    )


def evaluate_shard_drift_stateful(
    shard_id: str,
    summary: ReducedShardSummary,
    rule: RuleVersionRecord,
    checkpoint: IngotCheckpoint | None,
    gate_state: DriftGateState | None = None,
) -> StatefulDriftResult:
    """Classify a shard using an adaptive anchor with same-direction shift confirmation."""
    if summary.valid_count == 0:
        decision = DriftDecision(
            shard_id=shard_id,
            status="empty_skipped",
            oxygen_z=0.0,
            carbon_z=0.0,
            combined_z=0.0,
            z_limit=rule.drift_z_limit,
            applied_weight=0.0,
            reason_code="no_valid_samples",
        )
        return StatefulDriftResult(decision=decision, next_state=gate_state)

    # Only reuse a gate state produced under the same rule version; a version
    # change starts a fresh gate epoch so stale anchors never leak across recipes.
    use_gate = gate_state is not None and gate_state.rule_version == rule.version_id
    use_ckpt = (
        checkpoint is not None
        and checkpoint.valid_samples > 0
        and checkpoint.rule_version == rule.version_id
    )
    if use_gate:
        assert gate_state is not None
        o_anchor = gate_state.oxygen_anchor
        c_anchor = gate_state.carbon_anchor
    else:
        o_anchor = checkpoint.oxygen_mean_ppm if use_ckpt else rule.oxygen_scale_ref
        c_anchor = checkpoint.carbon_mean_ppm if use_ckpt else rule.carbon_scale_ref

    o_dev = summary.oxygen_mean_ppm - o_anchor
    c_dev = summary.carbon_mean_ppm - c_anchor
    o_z = compute_channel_z(
        summary.oxygen_mean_ppm, o_anchor, BASE_OXYGEN_SIGMA, summary.oxygen_std_ppm
    )
    c_z = compute_channel_z(
        summary.carbon_mean_ppm, c_anchor, BASE_CARBON_SIGMA, summary.carbon_std_ppm
    )
    combined_z = math.hypot(o_z, c_z)
    hard_limit = rule.drift_z_limit * 1.35
    direction = _excursion_direction(o_dev, c_dev, o_z, c_z)

    prev_streak = gate_state.streak if use_gate else 0
    prev_direction = gate_state.direction if use_gate else 0

    def _state(direction_: int, streak_: int, o_anchor_: float, c_anchor_: float) -> DriftGateState:
        return DriftGateState(
            ingot_id=summary.ingot_id,
            rule_version=rule.version_id,
            direction=direction_,
            streak=streak_,
            oxygen_anchor=o_anchor_,
            carbon_anchor=c_anchor_,
            updated_batch_id=shard_id,
        )

    # In-tolerance shard: process is normal — reset the excursion streak and keep
    # the adaptive anchor tracking the latest accepted level.
    if combined_z <= rule.drift_z_limit:
        next_state = _state(0, 0, summary.oxygen_mean_ppm, summary.carbon_mean_ppm)
        return StatefulDriftResult(
            _decision(shard_id, "accepted", o_z, c_z, combined_z, rule, 1.0,
                      "within_tolerance", 0, 0, False),
            next_state,
        )

    # A single severe excursion is always quarantined regardless of any streak:
    # confirming a shift must never let a genuinely bad shard through. The streak
    # is reset so one outlier cannot help fabricate a confirmed shift.
    if combined_z > hard_limit:
        next_state = _state(0, 0, o_anchor, c_anchor)
        return StatefulDriftResult(
            _decision(shard_id, "quarantined", o_z, c_z, combined_z, rule, 0.0,
                      "severe_inclusion_drift", 0, 0, False),
            next_state,
        )

    # Moderate excursion beyond the soft limit: accumulate same-direction evidence.
    same_direction = prev_direction != 0 and prev_direction == direction
    streak = prev_streak + 1 if same_direction else 1

    if streak >= SHIFT_CONFIRM_STREAK:
        # Sustained same-direction moderate drift confirmed as a real process shift.
        # Re-anchor to the current shard level and accept at full weight so good
        # crystals under the new process are no longer perpetually rejected.
        next_state = _state(0, 0, summary.oxygen_mean_ppm, summary.carbon_mean_ppm)
        return StatefulDriftResult(
            _decision(shard_id, "accepted", o_z, c_z, combined_z, rule, 1.0,
                      "confirmed_process_shift", direction, streak, True),
            next_state,
        )

    # Not yet enough evidence: downweight (never silently accept) and retain the
    # old anchor so a premature shift acknowledgement cannot mask a bad shard.
    next_state = _state(direction, streak, o_anchor, c_anchor)
    return StatefulDriftResult(
        _decision(shard_id, "downweighted", o_z, c_z, combined_z, rule,
                  SOFT_DOWNWEIGHT_FACTOR, "moderate_inclusion_drift",
                  direction, streak, False),
        next_state,
    )


def evaluate_shard_drift(
    shard_id: str,
    summary: ReducedShardSummary,
    rule: RuleVersionRecord,
    checkpoint: IngotCheckpoint | None,
    hard_quarantine_multiplier: float = 1.35,
) -> DriftDecision:
    """Backward-compatible stateless wrapper (no persistent shift confirmation)."""
    result = evaluate_shard_drift_stateful(shard_id, summary, rule, checkpoint, gate_state=None)
    return result.decision
