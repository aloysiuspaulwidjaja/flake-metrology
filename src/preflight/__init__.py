"""Layer 1: Optical pre-flight QC, 2D substrate plane fitting, and signed contrast."""

from src.preflight.contrast import (
    compute_optical_contrast,
    devignette_image,
    fit_background_plane,
)
from src.preflight.gate import (
    OpticalPreflightGate,
    PreflightResult,
    compute_vignetting_drop_pct,
)

__all__ = [
    "OpticalPreflightGate",
    "PreflightResult",
    "compute_optical_contrast",
    "compute_vignetting_drop_pct",
    "devignette_image",
    "fit_background_plane",
]
