"""Layer 2A unified detector contract, result dataclasses, and instance extractor."""

from __future__ import annotations

import gc
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
import torch


@dataclass
class FlakeInstance:
    """Single detected flake instance mapped to semantic class IDs 1..4."""

    instance_id: int
    class_id: int
    bbox_xyxy: tuple[int, int, int, int]
    area_px: int
    confidence: float
    centroid_xy: tuple[float, float]


@dataclass
class DetectionResult:
    """Standardized output returned by every Layer 2A detector."""

    detector_name: str
    semantic_mask: np.ndarray
    instances: list[FlakeInstance]
    latency_ms: float
    probs: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def semantic_mask_to_instances(
    mask_u8: np.ndarray,
    probs: np.ndarray | None = None,
    min_area_px: int = 50,
    conf_map: np.ndarray | None = None,
) -> list[FlakeInstance]:
    """Extract connected-component FlakeInstance list from semantic mask (0=BG, 1..4=layers).

    Filters out components smaller than min_area_px (default 50 px per EDA speck hygiene).
    """
    if mask_u8.ndim != 2:
        raise ValueError(f"Expected 2D semantic mask, got shape {mask_u8.shape}")

    raw_instances: list[tuple[int, int, tuple[int, int, int, int], float, tuple[float, float]]] = []
    for class_id in (1, 2, 3, 4):
        binary = (mask_u8 == class_id).astype(np.uint8)
        if not np.any(binary):
            continue
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            binary, connectivity=8
        )
        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < min_area_px:
                continue
            x = int(stats[lbl, cv2.CC_STAT_LEFT])
            y = int(stats[lbl, cv2.CC_STAT_TOP])
            w = int(stats[lbl, cv2.CC_STAT_WIDTH])
            h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            cx = float(centroids[lbl, 0])
            cy = float(centroids[lbl, 1])

            if probs is not None and probs.shape[0] > class_id:
                conf = float(np.mean(probs[class_id][labels == lbl]))
            elif conf_map is not None:
                conf = float(np.mean(conf_map[labels == lbl]))
            else:
                conf = 1.0
            conf = float(np.clip(conf, 0.0, 1.0))

            raw_instances.append((class_id, area, (x, y, x + w, y + h), conf, (cx, cy)))

    raw_instances.sort(key=lambda item: (item[0], -item[1]))
    return [
        FlakeInstance(
            instance_id=idx + 1,
            class_id=cid,
            bbox_xyxy=bbox,
            area_px=area,
            confidence=conf,
            centroid_xy=cent,
        )
        for idx, (cid, area, bbox, conf, cent) in enumerate(raw_instances)
    ]


class BaseDetector(ABC):
    """Abstract base class for all Layer 2A flake detectors."""

    name: str
    device: str

    @abstractmethod
    def predict(self, rgb_u8: np.ndarray) -> DetectionResult:
        """Run inference on RGB uint8 (H, W, 3) and return standardized DetectionResult."""

    def close(self) -> None:
        """Release model references and free unused GPU VRAM."""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
