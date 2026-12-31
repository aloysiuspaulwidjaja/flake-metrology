"""Layer 3: Overlap-aware stitching, inscribed device geometry, and marker-free finder cards."""

from src.metrology.constellation import (
    BulkLandmark,
    ConstellationSignature,
    extract_constellation,
    relocalize_target_from_constellation,
    render_finder_card,
)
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
    "BulkLandmark",
    "ConstellationSignature",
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
    "extract_constellation",
    "relocalize_target_from_constellation",
    "render_finder_card",
    "resolve_pixel_size",
]
