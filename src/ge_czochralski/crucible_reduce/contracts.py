"""Contracts for deterministic exact-decimal crucible block folding."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ChannelMomentState:
    """Exact decimal sufficient statistics for one physical channel."""

    count: int
    sum_dec: str
    m2_dec: str
    min_dec: str
    max_dec: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ShardFoldBlock:
    """Associative, mergeable exact-decimal reduction block for a shard or microbatch."""

    ingot_id: str
    rule_version: str
    shard_id: str
    valid_count: int
    masked_count: int
    oxygen: ChannelMomentState
    carbon: ChannelMomentState
    temp_k: ChannelMomentState
    log_oc: ChannelMomentState
    flux: ChannelMomentState
    canonical_key_xor: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReducedShardSummary:
    """Finalized deterministic statistics and SHA-256 fingerprint for reduced samples."""

    ingot_id: str
    rule_version: str
    valid_count: int
    masked_count: int
    oxygen_mean_ppm: float
    oxygen_std_ppm: float
    oxygen_sum_dec: str
    carbon_mean_ppm: float
    carbon_std_ppm: float
    carbon_sum_dec: str
    temp_mean_k: float
    temp_std_k: float
    log_oc_mean: float
    thermal_flux_mean: float
    digest_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
