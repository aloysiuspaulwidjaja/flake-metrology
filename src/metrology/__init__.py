"""Layer 3A: Overlap-aware tile stitching, inscribed device geometry, and clearances."""

from src.metrology.geometry import (
    DeviceSpec,
    FlakeMetrologyReport,
    InscribedCircle,
    InscribedRectangle,
    NOMINAL_PIXEL_SIZE_UM,
    analyze_tile_metrology,
    compute_clearances,
    compute_max_inscribed_circle,
    compute_max_inscribed_rectangle,
    detect_bulk_obstacle_mask,
    resolve_pixel_size,
)
from src.metrology.stitcher import (
    OverlapTileStitcher,
    StitchedChipResult,
    StitchedFlake,
    TilePlacement,
)

__all__ = [
    "DeviceSpec",
    "FlakeMetrologyReport",
    "InscribedCircle",
    "InscribedRectangle",
    "NOMINAL_PIXEL_SIZE_UM",
    "OverlapTileStitcher",
    "StitchedChipResult",
    "StitchedFlake",
    "TilePlacement",
    "analyze_tile_metrology",
    "compute_clearances",
    "compute_max_inscribed_circle",
    "compute_max_inscribed_rectangle",
    "detect_bulk_obstacle_mask",
    "resolve_pixel_size",
]
