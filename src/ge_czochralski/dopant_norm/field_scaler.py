"""Numerical scaling kernel with sentinel isolation, zero-var guard, and log clamping."""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from typing import Sequence

from ge_czochralski.puller_intake.contracts import PullerSample

from .contracts import NormalizedPoint, ScalingBaseline

LOG_RATIO_EPS: float = 1e-6
LOG_RATIO_CAP: float = 12.0
RAW_PPM_CAP: float = 1e6
FLUX_CAP: float = 50.0


def inspect_sample_validity(sample: PullerSample, mask_flag: bool) -> tuple[bool, str]:
    """Classify a slot as valid or masked (padding, sensor fault, non-finite, sentinel)."""
    if not mask_flag or sample.is_padding:
        return False, "padding_slot"
    if sample.sensor_flag != 0:
        return False, f"sensor_flag_{sample.sensor_flag}"
    fields = (
        sample.seed_rpm, sample.crucible_temp_k, sample.pull_rate_mmh,
        sample.melt_gap_mm, sample.oxygen_ppm, sample.carbon_ppm,
    )
    if any(not math.isfinite(val) for val in fields):
        return False, "non_finite_reading"
    if sample.crucible_temp_k <= 0.0 or sample.melt_gap_mm <= 0.0:
        return False, "sentinel_thermal_bounds"
    if sample.oxygen_ppm < 0.0 or sample.carbon_ppm < 0.0:
        return False, "sentinel_negative_dopant"
    if sample.pull_rate_mmh < 0.0 or sample.seed_rpm < 0.0:
        return False, "sentinel_negative_kinematics"
    return True, "ok"


def safe_scale_value(value: float, ref: float, span: float, eps: float) -> tuple[float, bool]:
    """Scale value relative to (ref, span) with strict zero-variance guard."""
    if not math.isfinite(span) or abs(span) < eps:
        return 0.0, True
    return (value - ref) / span, False


def stable_log_oc_ratio(oxygen_ppm: float, carbon_ppm: float) -> tuple[float, bool]:
    """Compute clamped log((O + eps) / (C + eps)) immune to zero or overflow spikes."""
    clamped = oxygen_ppm > RAW_PPM_CAP or carbon_ppm > RAW_PPM_CAP
    o_val, c_val = min(oxygen_ppm, RAW_PPM_CAP), min(carbon_ppm, RAW_PPM_CAP)
    ratio = math.log(o_val + LOG_RATIO_EPS) - math.log(c_val + LOG_RATIO_EPS)
    if abs(ratio) > LOG_RATIO_CAP:
        return math.copysign(LOG_RATIO_CAP, ratio), True
    return ratio, clamped


def stable_thermal_flux(
    crucible_temp_k: float, pull_rate_mmh: float, melt_gap_mm: float,
    temp_ref: float, temp_span: float, eps: float,
) -> tuple[float, bool]:
    """Compute bounded thermal-shield flux index in shifted log domain."""
    delta_t = crucible_temp_k - temp_ref
    clamped = abs(delta_t) > 200.0
    delta_t = max(-200.0, min(200.0, delta_t))
    denom = temp_span if abs(temp_span) >= eps else 1.0
    flux = (delta_t / denom) * math.log1p(min(pull_rate_mmh, 500.0) / max(melt_gap_mm, 0.5))
    if abs(flux) > FLUX_CAP:
        return math.copysign(FLUX_CAP, flux), True
    return flux, clamped


def shifted_decimal_std(values: Sequence[float]) -> float:
    """Compute non-negative standard deviation using anchor-shifted Decimal moments."""
    if len(values) <= 1:
        return 0.0
    with localcontext() as ctx:
        ctx.prec = 28
        dec_vals = [Decimal(str(v)) for v in values]
        anchor = dec_vals[0]
        shifted = [v - anchor for v in dec_vals]
        s1 = sum(shifted, Decimal("0"))
        s2 = sum((d * d for d in shifted), Decimal("0"))
        n_dec = Decimal(len(values))
        m2 = s2 - (s1 * s1) / n_dec
        return float((m2 / n_dec).sqrt()) if m2 > Decimal("0") else 0.0


def normalize_sample_slot(
    sample: PullerSample, mask_flag: bool, baseline: ScalingBaseline
) -> tuple[NormalizedPoint, bool]:
    """Transform one sample slot into a NormalizedPoint, returning (point, was_clamped)."""
    valid, reason = inspect_sample_validity(sample, mask_flag)
    if not valid:
        return (
            NormalizedPoint(
                sample.sample_id, sample.ingot_id, sample.furnace_zone, sample.epoch_sec,
                False, reason, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False,
            ),
            False,
        )
    s_o, g_o = safe_scale_value(sample.oxygen_ppm, baseline.oxygen_ref, baseline.oxygen_span, baseline.zero_var_eps)
    s_c, g_c = safe_scale_value(sample.carbon_ppm, baseline.carbon_ref, baseline.carbon_span, baseline.zero_var_eps)
    s_t, g_t = safe_scale_value(sample.crucible_temp_k, baseline.temp_ref, baseline.temp_span, baseline.zero_var_eps)
    log_oc, c_oc = stable_log_oc_ratio(sample.oxygen_ppm, sample.carbon_ppm)
    flux, c_fx = stable_thermal_flux(
        sample.crucible_temp_k, sample.pull_rate_mmh, sample.melt_gap_mm,
        baseline.temp_ref, baseline.temp_span, baseline.zero_var_eps,
    )
    pt = NormalizedPoint(
        sample.sample_id, sample.ingot_id, sample.furnace_zone, sample.epoch_sec,
        True, "ok", sample.oxygen_ppm, sample.carbon_ppm, sample.crucible_temp_k,
        s_o, s_c, s_t, log_oc, flux, g_o or g_c or g_t,
    )
    return pt, (c_oc or c_fx)
