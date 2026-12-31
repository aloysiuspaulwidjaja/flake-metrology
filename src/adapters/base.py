"""Layer 0 hardware contract: dataclasses and abstract microscope adapter."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass
class ScanTile:
    """Single microscope field-of-view tile with optional ground-truth mask and stage metadata."""

    tile_id: str
    split: str
    subset: str
    image_path: Path
    mask_path: Path | None = None
    row_idx: int | None = None
    col_idx: int | None = None
    stage_x_um: float | None = None
    stage_y_um: float | None = None
    pixel_size_um: float | None = None
    material: str = "graphene"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ScanFolder:
    """Collection of microscope tiles belonging to a single scan, wafer, or dataset split."""

    name: str
    root_dir: Path
    material: str
    tiles: list[ScanTile]
    metadata: dict[str, Any] = field(default_factory=dict)


class MicroscopeAdapter(ABC):
    """Abstract interface decoupling downstream metrology from microscope/dataset storage."""

    @abstractmethod
    def load_scan(self, *args: Any, **kwargs: Any) -> ScanFolder:
        """Discover and return a ScanFolder populated with ScanTile records."""

    def load_tile_image(self, tile: ScanTile) -> np.ndarray:
        """Load a tile image in RGB uint8 (H, W, 3) format."""
        img_bgr = cv2.imread(str(tile.image_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise IOError(f"Failed to read tile image: {tile.image_path}")
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    def load_tile_mask(self, tile: ScanTile) -> np.ndarray | None:
        """Load a tile semantic mask as single-channel uint8 (H, W), or None if absent."""
        if tile.mask_path is None:
            return None
        mask = cv2.imread(str(tile.mask_path), cv2.IMREAD_UNCHANGED)
        if mask is None:
            raise IOError(f"Failed to read tile mask: {tile.mask_path}")
        if mask.ndim != 2:
            raise ValueError(
                f"Expected single-channel 2D mask, got shape {mask.shape}: {tile.mask_path}"
            )
        if not np.issubdtype(mask.dtype, np.integer):
            raise ValueError(
                f"Expected integer mask dtype, got {mask.dtype}: {tile.mask_path}"
            )
        return mask.astype(np.uint8, copy=False)
