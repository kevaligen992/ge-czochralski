"""Cross-batch dopant feature scaling, sentinel masking, and zero-variance protection."""

from .contracts import (
    NormalizedFrame,
    NormalizedPoint,
    ScalingBaseline,
    ScalingDiagnostics,
)
from .service import DopantNormService

__all__ = [
    "DopantNormService",
    "NormalizedFrame",
    "NormalizedPoint",
    "ScalingBaseline",
    "ScalingDiagnostics",
]
