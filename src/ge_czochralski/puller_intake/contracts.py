"""Data contracts for Ge Czochralski thermal-shield sampling and microbatch frames."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

VALID_FURNACE_ZONES: frozenset[str] = frozenset(
    {"shield_upper", "shield_mid", "melt_collar", "crucible_rim"}
)


@dataclass(frozen=True)
class PullerSample:
    """Single inline optical/FTIR measurement on a Ge Czochralski puller."""

    sample_id: str
    ingot_id: str
    furnace_zone: str
    epoch_sec: float
    seed_rpm: float
    crucible_temp_k: float
    pull_rate_mmh: float
    melt_gap_mm: float
    oxygen_ppm: float
    carbon_ppm: float
    sensor_flag: int = 0
    is_padding: bool = False

    def canonical_key(self) -> tuple[str, str]:
        return (self.ingot_id, self.sample_id)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "PullerSample":
        return cls(
            sample_id=str(payload["sample_id"]),
            ingot_id=str(payload["ingot_id"]),
            furnace_zone=str(payload.get("furnace_zone", "shield_mid")),
            epoch_sec=float(payload["epoch_sec"]),
            seed_rpm=float(payload.get("seed_rpm", 12.0)),
            crucible_temp_k=float(payload["crucible_temp_k"]),
            pull_rate_mmh=float(payload.get("pull_rate_mmh", 24.0)),
            melt_gap_mm=float(payload.get("melt_gap_mm", 18.0)),
            oxygen_ppm=float(payload["oxygen_ppm"]),
            carbon_ppm=float(payload["carbon_ppm"]),
            sensor_flag=int(payload.get("sensor_flag", 0)),
            is_padding=bool(payload.get("is_padding", False)),
        )


@dataclass(frozen=True)
class IntakeWindowSpec:
    """Strict half-open pulling window [window_start, window_end) and packing config."""

    ingot_id: str
    window_start: float
    window_end: float
    microbatch_size: int = 8
    pad_to_fixed_size: bool = True
    shard_count: int = 1

    def validate(self) -> None:
        if self.window_end <= self.window_start:
            raise ValueError("window_end must be strictly greater than window_start")
        if self.microbatch_size <= 0:
            raise ValueError("microbatch_size must be positive")
        if self.shard_count <= 0:
            raise ValueError("shard_count must be positive")


@dataclass(frozen=True)
class MicrobatchFrame:
    """Fixed- or variable-width microbatch shard with explicit active mask."""

    frame_id: str
    ingot_id: str
    shard_index: int
    window_start: float
    window_end: float
    samples: tuple[PullerSample, ...]
    active_mask: tuple[bool, ...]
    padded_slots: int

    @property
    def active_count(self) -> int:
        return sum(1 for flag in self.active_mask if flag)


@dataclass(frozen=True)
class WindowSliceReport:
    """Outcome of partitioning raw samples into half-open window microbatch frames."""

    ingot_id: str
    window_start: float
    window_end: float
    frames: tuple[MicrobatchFrame, ...]
    in_window_count: int
    late_or_early_excluded: int
    duplicate_dropped: int
    total_padded_slots: int
