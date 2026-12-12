"""Microbatch sharding, padding masks, and strict pulling time-window intake."""

from .contracts import (
    IntakeWindowSpec,
    MicrobatchFrame,
    PullerSample,
    WindowSliceReport,
)
from .service import PullerIntakeService

__all__ = [
    "IntakeWindowSpec",
    "MicrobatchFrame",
    "PullerIntakeService",
    "PullerSample",
    "WindowSliceReport",
]
