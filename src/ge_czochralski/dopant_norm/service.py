"""Service facade for dopant feature normalization and baseline construction."""

from __future__ import annotations

from typing import Sequence

from ge_czochralski.ingot_ledger.contracts import RuleVersionRecord
from ge_czochralski.puller_intake.contracts import MicrobatchFrame

from .contracts import NormalizedFrame, NormalizedPoint, ScalingBaseline, ScalingDiagnostics
from .field_scaler import normalize_sample_slot, shifted_decimal_std


class DopantNormService:
    """Applies versioned dopant scaling while guaranteeing zero-contribution for masked slots."""

    def baseline_from_rule(
        self,
        rule: RuleVersionRecord,
        oxygen_span: float = 2.5,
        carbon_span: float = 0.8,
        temp_span: float = 5.0,
    ) -> ScalingBaseline:
        """Build a batch-size-invariant scaling baseline anchored to an active rule version."""
        return ScalingBaseline(
            rule_version=rule.version_id,
            oxygen_ref=rule.oxygen_scale_ref,
            oxygen_span=oxygen_span,
            carbon_ref=rule.carbon_scale_ref,
            carbon_span=carbon_span,
            temp_ref=rule.temp_scale_ref,
            temp_span=temp_span,
        )

    def fit_empirical_baseline(
        self,
        frames: Sequence[MicrobatchFrame],
        rule: RuleVersionRecord,
    ) -> ScalingBaseline:
        """Estimate dispersion using shifted Decimal variance with zero-variance protection."""
        o_vals: list[float] = []
        c_vals: list[float] = []
        t_vals: list[float] = []
        for frame in frames:
            for sample, active in zip(frame.samples, frame.active_mask):
                if active and not sample.is_padding and sample.sensor_flag == 0:
                    if sample.oxygen_ppm >= 0.0 and sample.carbon_ppm >= 0.0 and sample.crucible_temp_k > 0.0:
                        o_vals.append(sample.oxygen_ppm)
                        c_vals.append(sample.carbon_ppm)
                        t_vals.append(sample.crucible_temp_k)
        o_ref = sum(o_vals) / len(o_vals) if o_vals else rule.oxygen_scale_ref
        c_ref = sum(c_vals) / len(c_vals) if c_vals else rule.carbon_scale_ref
        t_ref = sum(t_vals) / len(t_vals) if t_vals else rule.temp_scale_ref
        return ScalingBaseline(
            rule_version=rule.version_id,
            oxygen_ref=o_ref,
            oxygen_span=shifted_decimal_std(o_vals),
            carbon_ref=c_ref,
            carbon_span=shifted_decimal_std(c_vals),
            temp_ref=t_ref,
            temp_span=shifted_decimal_std(t_vals),
        )

    def normalize_frame(
        self,
        frame: MicrobatchFrame,
        baseline: ScalingBaseline,
    ) -> NormalizedFrame:
        """Normalize all slots in a microbatch frame, isolating padding and sentinel values."""
        points: list[NormalizedPoint] = []
        valid_slots = 0
        padded_masked = 0
        sentinel_masked = 0
        clamped_count = 0
        for sample, mask_flag in zip(frame.samples, frame.active_mask):
            point, was_clamped = normalize_sample_slot(sample, mask_flag, baseline)
            points.append(point)
            if point.valid:
                valid_slots += 1
                if was_clamped:
                    clamped_count += 1
            elif point.mask_reason == "padding_slot":
                padded_masked += 1
            else:
                sentinel_masked += 1

        zero_guarded: list[str] = []
        if abs(baseline.oxygen_span) < baseline.zero_var_eps:
            zero_guarded.append("oxygen_ppm")
        if abs(baseline.carbon_span) < baseline.zero_var_eps:
            zero_guarded.append("carbon_ppm")
        if abs(baseline.temp_span) < baseline.zero_var_eps:
            zero_guarded.append("crucible_temp_k")

        diagnostics = ScalingDiagnostics(
            total_slots=len(frame.samples),
            valid_slots=valid_slots,
            padded_masked=padded_masked,
            sentinel_masked=sentinel_masked,
            zero_var_guarded_fields=tuple(zero_guarded),
            clamped_log_count=clamped_count,
        )
        return NormalizedFrame(
            frame_id=frame.frame_id,
            ingot_id=frame.ingot_id,
            shard_index=frame.shard_index,
            rule_version=baseline.rule_version,
            points=tuple(points),
            diagnostics=diagnostics,
        )

    def normalize_frames(
        self,
        frames: Sequence[MicrobatchFrame],
        baseline: ScalingBaseline,
    ) -> tuple[NormalizedFrame, ...]:
        """Batch-normalize a sequence of microbatch frames under one scaling baseline."""
        return tuple(self.normalize_frame(frame, baseline) for frame in frames)
