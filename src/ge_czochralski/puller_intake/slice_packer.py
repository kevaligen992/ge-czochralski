"""Window filtering, deterministic sharding, and padded microbatch frame packing."""

from __future__ import annotations

import hashlib
from typing import Sequence

from .contracts import IntakeWindowSpec, MicrobatchFrame, PullerSample


def is_in_half_open_window(epoch_sec: float, window_start: float, window_end: float) -> bool:
    """Return True iff epoch_sec lies strictly within [window_start, window_end)."""
    return window_start <= epoch_sec < window_end


def make_padding_sample(ingot_id: str, frame_id: str, slot_idx: int, window_start: float) -> PullerSample:
    """Construct an explicit sentinel-laden padding slot to verify zero-contribution."""
    return PullerSample(
        sample_id=f"__PAD__:{frame_id}:{slot_idx}",
        ingot_id=ingot_id,
        furnace_zone="shield_mid",
        epoch_sec=window_start,
        seed_rpm=-999.0,
        crucible_temp_k=-999.0,
        pull_rate_mmh=-999.0,
        melt_gap_mm=-999.0,
        oxygen_ppm=-9999.0,
        carbon_ppm=-9999.0,
        sensor_flag=9,
        is_padding=True,
    )


def assign_shard_index(sample: PullerSample, shard_count: int) -> int:
    """Deterministically assign a sample to a furnace-zone shard using stable hashing."""
    if shard_count <= 1:
        return 0
    token = f"{sample.ingot_id}|{sample.furnace_zone}|{sample.sample_id}".encode("utf-8")
    digest = hashlib.blake2b(token, digest_size=8).digest()
    return int.from_bytes(digest, "big") % shard_count


def filter_and_dedup_samples(
    samples: Sequence[PullerSample],
    spec: IntakeWindowSpec,
) -> tuple[list[PullerSample], int, int]:
    """Filter by ingot_id and strict [start, end) window, deduplicating by sample_id."""
    accepted: list[PullerSample] = []
    seen_ids: set[str] = set()
    excluded_outside = 0
    duplicate_dropped = 0
    for sample in samples:
        if sample.is_padding:
            continue
        if sample.ingot_id != spec.ingot_id:
            excluded_outside += 1
            continue
        if not is_in_half_open_window(sample.epoch_sec, spec.window_start, spec.window_end):
            excluded_outside += 1
            continue
        if sample.sample_id in seen_ids:
            duplicate_dropped += 1
            continue
        seen_ids.add(sample.sample_id)
        accepted.append(sample)
    return accepted, excluded_outside, duplicate_dropped


def pack_shard_frames(
    samples: Sequence[PullerSample],
    spec: IntakeWindowSpec,
) -> tuple[tuple[MicrobatchFrame, ...], int]:
    """Partition samples into shards and fixed-size padded microbatch frames."""
    buckets: dict[int, list[PullerSample]] = {idx: [] for idx in range(spec.shard_count)}
    for sample in samples:
        buckets[assign_shard_index(sample, spec.shard_count)].append(sample)

    frames: list[MicrobatchFrame] = []
    total_padded = 0
    for shard_idx in range(spec.shard_count):
        shard_items = buckets[shard_idx]
        if not shard_items:
            continue
        chunk_num = 0
        for start in range(0, len(shard_items), spec.microbatch_size):
            chunk = list(shard_items[start : start + spec.microbatch_size])
            frame_id = f"{spec.ingot_id}:s{shard_idx}:f{chunk_num}"
            mask = [True] * len(chunk)
            padded = 0
            if spec.pad_to_fixed_size and len(chunk) < spec.microbatch_size:
                needed = spec.microbatch_size - len(chunk)
                for slot_idx in range(needed):
                    chunk.append(
                        make_padding_sample(spec.ingot_id, frame_id, slot_idx, spec.window_start)
                    )
                    mask.append(False)
                padded = needed
                total_padded += needed
            frames.append(
                MicrobatchFrame(
                    frame_id=frame_id,
                    ingot_id=spec.ingot_id,
                    shard_index=shard_idx,
                    window_start=spec.window_start,
                    window_end=spec.window_end,
                    samples=tuple(chunk),
                    active_mask=tuple(mask),
                    padded_slots=padded,
                )
            )
            chunk_num += 1
    return tuple(frames), total_padded
