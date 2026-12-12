"""Exact 28-digit Decimal shifted-moment block reduction and associative merging."""

from __future__ import annotations

import hashlib
from decimal import Decimal, InvalidOperation, localcontext
from typing import Sequence

from ge_czochralski.dopant_norm.contracts import NormalizedPoint

from .contracts import ChannelMomentState, ReducedShardSummary, ShardFoldBlock

DECIMAL_PREC = 28
QUANT_10 = Decimal("0.0000000001")
_FRACTIONAL_DIGITS = 10
# Largest magnitude that still keeps DECIMAL_PREC significant digits once quantized
# to the 10-decimal quantum (the integer part may use all but the fractional digits).
_DECIMAL_SAT_INTEGER = Decimal("9" * (DECIMAL_PREC - _FRACTIONAL_DIGITS))
_DECIMAL_SAT_MAX = _DECIMAL_SAT_INTEGER + (Decimal("9" * _FRACTIONAL_DIGITS) / Decimal(10 ** _FRACTIONAL_DIGITS))
_DECIMAL_SAT_MIN = -_DECIMAL_SAT_MAX


def safe_quantize(value: Decimal, quantum: Decimal = QUANT_10) -> Decimal:
    """Quantize without raising on overflow; out-of-precision values are saturated.

    Guards the exact-decimal pipeline against extreme corrupted magnitudes that
    exceed the 28-digit working precision (``Decimal.quantize`` would otherwise
    raise ``InvalidOperation`` and crash the whole batch). Normal in-range values
    are quantized unchanged, so high-baseline small-variance precision is preserved.
    """
    if not value.is_finite():
        return Decimal("0").quantize(quantum)
    try:
        return value.quantize(quantum)
    except InvalidOperation:
        # The magnitude needs more than DECIMAL_PREC significant digits: saturate
        # to the largest representable value carrying the requested quantum.
        bound = _DECIMAL_SAT_MAX if value > 0 else _DECIMAL_SAT_MIN
        if quantum == QUANT_10:
            return bound
        return bound.quantize(quantum)  # pragma: no cover - defensive generic path


def empty_channel_state() -> ChannelMomentState:
    return ChannelMomentState(0, "0", "0", "0", "0")


def fold_channel_values(values: Sequence[float]) -> ChannelMomentState:
    """Compute exact sum and anchor-shifted second central moment in 28-digit Decimal."""
    n = len(values)
    if n == 0:
        return empty_channel_state()
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        dec_vals = [Decimal(str(v)) for v in values]
        anchor = dec_vals[0]
        total, s1, s2 = Decimal("0"), Decimal("0"), Decimal("0")
        vmin, vmax = anchor, anchor
        for val in dec_vals:
            total += val
            diff = val - anchor
            s1 += diff
            s2 += diff * diff
            vmin = val if val < vmin else vmin
            vmax = val if val > vmax else vmax
        m2 = max(Decimal("0"), s2 - (s1 * s1) / Decimal(n))
        return ChannelMomentState(n, str(total), str(m2), str(vmin), str(vmax))


def merge_channel_states(left: ChannelMomentState, right: ChannelMomentState) -> ChannelMomentState:
    """Associatively merge two channel states via exact parallel-axis moment formula."""
    if left.count == 0:
        return right
    if right.count == 0:
        return left
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        n_a, n_b = Decimal(left.count), Decimal(right.count)
        n_tot = n_a + n_b
        sum_a, sum_b = Decimal(left.sum_dec), Decimal(right.sum_dec)
        delta = (sum_b / n_b) - (sum_a / n_a)
        m2_tot = Decimal(left.m2_dec) + Decimal(right.m2_dec) + (delta * delta) * (n_a * n_b / n_tot)
        m2_tot = max(Decimal("0"), m2_tot)
        vmin = min(Decimal(left.min_dec), Decimal(right.min_dec))
        vmax = max(Decimal(left.max_dec), Decimal(right.max_dec))
        return ChannelMomentState(left.count + right.count, str(sum_a + sum_b), str(m2_tot), str(vmin), str(vmax))


def xor_key_hashes(keys: Sequence[tuple[str, str]]) -> str:
    """Order-invariant 128-bit XOR fingerprint of canonical sample keys."""
    acc = 0
    for ingot_id, sample_id in keys:
        digest = hashlib.blake2b(f"{ingot_id}|{sample_id}".encode("utf-8"), digest_size=16).digest()
        acc ^= int.from_bytes(digest, "big")
    return f"{acc:032x}"


def merge_xor_hex(left_hex: str, right_hex: str) -> str:
    return f"{(int(left_hex, 16) ^ int(right_hex, 16)):032x}"


def fold_normalized_points(
    points: Sequence[NormalizedPoint], ingot_id: str, rule_version: str, shard_id: str
) -> ShardFoldBlock:
    """Sort valid points canonically and fold into an associative ShardFoldBlock."""
    valid_pts = sorted((p for p in points if p.valid), key=lambda p: p.canonical_key())
    return ShardFoldBlock(
        ingot_id=ingot_id, rule_version=rule_version, shard_id=shard_id,
        valid_count=len(valid_pts), masked_count=len(points) - len(valid_pts),
        oxygen=fold_channel_values([p.oxygen_ppm for p in valid_pts]),
        carbon=fold_channel_values([p.carbon_ppm for p in valid_pts]),
        temp_k=fold_channel_values([p.crucible_temp_k for p in valid_pts]),
        log_oc=fold_channel_values([p.log_oc_ratio for p in valid_pts]),
        flux=fold_channel_values([p.thermal_flux_index for p in valid_pts]),
        canonical_key_xor=xor_key_hashes([p.canonical_key() for p in valid_pts]),
    )


def _channel_mean_std(state: ChannelMomentState) -> tuple[Decimal, Decimal]:
    if state.count == 0:
        return Decimal("0"), Decimal("0")
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        n_dec = Decimal(state.count)
        mean = Decimal(state.sum_dec) / n_dec
        var = Decimal(state.m2_dec) / n_dec
        return mean, (var.sqrt() if var > Decimal("0") else Decimal("0"))


def finalize_fold_block(block: ShardFoldBlock) -> ReducedShardSummary:
    """Convert a merged ShardFoldBlock into deterministic stats and SHA-256 digest."""
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        o_m, o_s = _channel_mean_std(block.oxygen)
        c_m, c_s = _channel_mean_std(block.carbon)
        t_m, t_s = _channel_mean_std(block.temp_k)
        loc_m, _ = _channel_mean_std(block.log_oc)
        fx_m, _ = _channel_mean_std(block.flux)
        q = lambda val: format(safe_quantize(val), "f")
        payload = "|".join([
            block.ingot_id, block.rule_version, str(block.valid_count), block.canonical_key_xor,
            q(o_m), q(o_s), q(c_m), q(c_s), q(t_m), q(t_s), q(loc_m), q(fx_m),
        ])
        return ReducedShardSummary(
            block.ingot_id, block.rule_version, block.valid_count, block.masked_count,
            float(safe_quantize(o_m)), float(safe_quantize(o_s)),
            str(safe_quantize(Decimal(block.oxygen.sum_dec))),
            float(safe_quantize(c_m)), float(safe_quantize(c_s)),
            str(safe_quantize(Decimal(block.carbon.sum_dec))),
            float(safe_quantize(t_m)), float(safe_quantize(t_s)),
            float(safe_quantize(loc_m)), float(safe_quantize(fx_m)),
            hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        )
