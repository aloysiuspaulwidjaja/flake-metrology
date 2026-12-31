"""Layer 2B: Sub-flake terrace decomposition and optical cleanliness scoring."""

from src.terrace.decomposer import (
    CleanFlakeComponent,
    SubFlakeTerraceDecomposer,
    TerraceCalibrator,
    TerraceDecompositionResult,
    compute_component_cleanliness,
    fit_1L_contrast_profile,
)

__all__ = [
    "CleanFlakeComponent",
    "SubFlakeTerraceDecomposer",
    "TerraceCalibrator",
    "TerraceDecompositionResult",
    "compute_component_cleanliness",
    "fit_1L_contrast_profile",
]
