"""Service facade for Ge Czochralski microbatch intake and window slicing."""

from __future__ import annotations

from typing import Sequence

from .contracts import IntakeWindowSpec, MicrobatchFrame, PullerSample, WindowSliceReport
from .slice_packer import filter_and_dedup_samples, pack_shard_frames


class PullerIntakeService:
    """Intake coordinator enforcing half-open pulling windows and fixed-frame packing."""

    def slice_window(
        self,
        samples: Sequence[PullerSample],
        spec: IntakeWindowSpec,
    ) -> WindowSliceReport:
        spec.validate()
        accepted, excluded, duplicates = filter_and_dedup_samples(samples, spec)
        frames, total_padded = pack_shard_frames(accepted, spec)
        return WindowSliceReport(
            ingot_id=spec.ingot_id,
            window_start=spec.window_start,
            window_end=spec.window_end,
            frames=frames,
            in_window_count=len(accepted),
            late_or_early_excluded=excluded,
            duplicate_dropped=duplicates,
            total_padded_slots=total_padded,
        )

    def partition_adjacent_windows(
        self,
        samples: Sequence[PullerSample],
        ingot_id: str,
        boundaries: Sequence[float],
        microbatch_size: int = 8,
        pad_to_fixed_size: bool = True,
    ) -> list[WindowSliceReport]:
        """Slice a stream across consecutive [b_i, b_{i+1}) windows with zero overlap."""
        if len(boundaries) < 2:
            raise ValueError("boundaries must contain at least two monotonically increasing points")
        reports: list[WindowSliceReport] = []
        for idx in range(len(boundaries) - 1):
            start = boundaries[idx]
            end = boundaries[idx + 1]
            spec = IntakeWindowSpec(
                ingot_id=ingot_id,
                window_start=start,
                window_end=end,
                microbatch_size=microbatch_size,
                pad_to_fixed_size=pad_to_fixed_size,
            )
            reports.append(self.slice_window(samples, spec))
        return reports

    def pack_single_frame(
        self,
        samples: Sequence[PullerSample],
        ingot_id: str,
        window_start: float,
        window_end: float,
        microbatch_size: int,
        pad_to_fixed_size: bool = True,
    ) -> tuple[MicrobatchFrame, ...]:
        """Convenience wrapper returning packed microbatch frames directly."""
        spec = IntakeWindowSpec(
            ingot_id=ingot_id,
            window_start=window_start,
            window_end=window_end,
            microbatch_size=microbatch_size,
            pad_to_fixed_size=pad_to_fixed_size,
        )
        return self.slice_window(samples, spec).frames
