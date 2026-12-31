"""Layer 3A: Overlap-aware tile stitcher preventing double-counting & recovering seam flakes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from src.metrology.geometry import (
    DeviceSpec,
    FlakeMetrologyReport,
    NOMINAL_PIXEL_SIZE_UM,
    analyze_tile_metrology,
    resolve_pixel_size,
)
from src.preflight import PreflightResult


@dataclass
class TilePlacement:
    """Single tile placed on a global chip canvas with integer top-left pixel offset."""

    tile_id: str
    x0: int
    y0: int
    rgb_u8: np.ndarray
    refined_mask_u8: np.ndarray
    contrast_map_f32: np.ndarray
    obstacle_mask_u8: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class StitchedFlake:
    """Deduplicated global 1-Layer flake with source tile ownership and Layer 3A metrology."""

    report: FlakeMetrologyReport
    source_tile_ids: list[str]
    crossed_seam: bool


@dataclass
class StitchedChipResult:
    """Unified stitched chip canvas, overlap verification stats, and deduplicated flakes."""

    canvas_hw: tuple[int, int]
    rgb_canvas: np.ndarray
    mask_canvas: np.ndarray
    contrast_canvas: np.ndarray
    obstacle_canvas: np.ndarray
    flakes: list[StitchedFlake]
    raw_tile_1L_count: int
    dedup_global_1L_count: int
    phase_correlations: list[dict[str, Any]]
    pixel_size_um: float
    pixel_size_source: str


def _verify_overlap_phase_correlate(
    a: TilePlacement, b: TilePlacement
) -> dict[str, Any] | None:
    """Verify relative alignment of two overlapping tiles using cv2.phaseCorrelate (float64)."""
    ah, aw = a.rgb_u8.shape[:2]
    bh, bw = b.rgb_u8.shape[:2]

    ix0 = max(a.x0, b.x0)
    iy0 = max(a.y0, b.y0)
    ix1 = min(a.x0 + aw, b.x0 + bw)
    iy1 = min(a.y0 + ah, b.y0 + bh)
    if (ix1 - ix0) < 32 or (iy1 - iy0) < 32:
        return None

    crop_a = a.rgb_u8[iy0 - a.y0 : iy1 - a.y0, ix0 - a.x0 : ix1 - a.x0]
    crop_b = b.rgb_u8[iy0 - b.y0 : iy1 - b.y0, ix0 - b.x0 : ix1 - b.x0]

    gray_a = cv2.cvtColor(crop_a.astype(np.float32), cv2.COLOR_RGB2GRAY).astype(np.float64)
    gray_b = cv2.cvtColor(crop_b.astype(np.float32), cv2.COLOR_RGB2GRAY).astype(np.float64)
    (dx, dy), response = cv2.phaseCorrelate(gray_a, gray_b)
    return {
        "tile_a": a.tile_id,
        "tile_b": b.tile_id,
        "overlap_hw": [int(iy1 - iy0), int(ix1 - ix0)],
        "dx_px": float(dx),
        "dy_px": float(dy),
        "response": float(response),
    }


class OverlapTileStitcher:
    """Stitch overlapping microscope tiles into a unified chip canvas without double-counting."""

    def __init__(
        self,
        pixel_size_um: float | None = None,
        spec: DeviceSpec | None = None,
        min_area_px: int = 50,
        angle_step_deg: float = 10.0,
        sigma_ref: float = 0.035,
        verify_phase_correlation: bool = True,
    ) -> None:
        self.pixel_size_um, self.pixel_size_source = resolve_pixel_size(pixel_size_um)
        self.spec = spec if spec is not None else DeviceSpec()
        self.min_area_px = int(min_area_px)
        self.angle_step_deg = float(angle_step_deg)
        self.sigma_ref = float(sigma_ref)
        self.verify_phase_correlation = bool(verify_phase_correlation)

    def stitch(self, placements: list[TilePlacement]) -> StitchedChipResult:
        if not placements:
            raise ValueError("OverlapTileStitcher.stitch received empty placements list.")

        # Shift origin so minimum (x0, y0) is (0, 0)
        min_x = min(p.x0 for p in placements)
        min_y = min(p.y0 for p in placements)
        max_x = max(p.x0 + p.rgb_u8.shape[1] for p in placements)
        max_y = max(p.y0 + p.rgb_u8.shape[0] for p in placements)
        canvas_w = int(max_x - min_x)
        canvas_h = int(max_y - min_y)

        # Accumulators for seamless RGB & contrast blending across overlaps
        rgb_sum = np.zeros((canvas_h, canvas_w, 3), dtype=np.float64)
        contrast_sum = np.zeros((canvas_h, canvas_w, 3), dtype=np.float64)
        weight_sum = np.zeros((canvas_h, canvas_w), dtype=np.float64)

        mask_1l_union = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
        mask_thicker = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
        obstacle_union = np.zeros((canvas_h, canvas_w), dtype=np.uint8)

        # Per-tile bitmask/ownership tracking for seam-crossing attribution
        tile_1l_regions: list[tuple[str, int, int, np.ndarray]] = []
        raw_tile_1l_count = 0

        for p in placements:
            h, w = p.rgb_u8.shape[:2]
            x0 = int(p.x0 - min_x)
            y0 = int(p.y0 - min_y)
            rgb_sum[y0 : y0 + h, x0 : x0 + w] += p.rgb_u8.astype(np.float64)
            contrast_sum[y0 : y0 + h, x0 : x0 + w] += p.contrast_map_f32.astype(np.float64)
            weight_sum[y0 : y0 + h, x0 : x0 + w] += 1.0

            m1 = (p.refined_mask_u8 == 1).astype(np.uint8)
            mask_1l_union[y0 : y0 + h, x0 : x0 + w] = np.maximum(
                mask_1l_union[y0 : y0 + h, x0 : x0 + w], m1
            )
            # Keep highest layer ID for >= 2L terraces
            m_hi = np.where(p.refined_mask_u8 >= 2, p.refined_mask_u8, 0).astype(np.uint8)
            mask_thicker[y0 : y0 + h, x0 : x0 + w] = np.maximum(
                mask_thicker[y0 : y0 + h, x0 : x0 + w], m_hi
            )
            if p.obstacle_mask_u8 is not None:
                obstacle_union[y0 : y0 + h, x0 : x0 + w] = np.maximum(
                    obstacle_union[y0 : y0 + h, x0 : x0 + w],
                    (p.obstacle_mask_u8 > 0).astype(np.uint8),
                )

            if np.any(m1):
                n_lbl, _lbls, stats, _ = cv2.connectedComponentsWithStats(m1, connectivity=8)
                raw_tile_1l_count += sum(
                    1 for lbl in range(1, n_lbl) if int(stats[lbl, cv2.CC_STAT_AREA]) >= self.min_area_px
                )
                tile_1l_regions.append((p.tile_id, x0, y0, m1))

        safe_w = np.maximum(weight_sum, 1.0)[..., None]
        rgb_canvas = np.clip(rgb_sum / safe_w, 0.0, 255.0).astype(np.uint8)
        contrast_canvas = (contrast_sum / safe_w).astype(np.float32)

        # Union of 1L takes precedence over unlabeled BG; thicker >=2L stays only where not 1L
        mask_canvas = np.where(mask_1l_union > 0, 1, mask_thicker).astype(np.uint8)

        # Optional phase-correlation verification on overlapping tile pairs
        phase_corrs: list[dict[str, Any]] = []
        if self.verify_phase_correlation:
            for i in range(len(placements)):
                for j in range(i + 1, len(placements)):
                    pc = _verify_overlap_phase_correlate(placements[i], placements[j])
                    if pc is not None:
                        phase_corrs.append(pc)

        # Re-run full Layer 3A metrology on unified stitched canvas
        dummy_pf = PreflightResult(
            devignetted_rgb=rgb_canvas,
            contrast_map=contrast_canvas,
            bg_plane=np.full_like(contrast_canvas, 128.0),
            focus_score=0.0,
            focus_ok=True,
            vignetting_before_pct=0.0,
            vignetting_after_pct=0.0,
            clipped_fraction=0.0,
            saturation_ok=True,
            passed=True,
            latency_ms=0.0,
        )
        reports = analyze_tile_metrology(
            tile_id="stitched_chip",
            rgb_u8=rgb_canvas,
            clean_1L_components=None,
            refined_mask_u8=mask_canvas,
            preflight_result=dummy_pf,
            pixel_size_um=self.pixel_size_um,
            spec=self.spec,
            sigma_ref=self.sigma_ref,
            min_area_px=self.min_area_px,
            angle_step_deg=self.angle_step_deg,
            precomputed_obstacle_mask=obstacle_union if np.any(obstacle_union) else None,
        )

        # Attribute each global 1L connected component to its contributing source tile(s)
        _, g_labels = cv2.connectedComponents(mask_1l_union, connectivity=8)
        stitched_flakes: list[StitchedFlake] = []
        for rep in reports:
            cx, cy = int(round(rep.centroid_xy[0])), int(round(rep.centroid_xy[1]))
            x0, y0, x1, y1 = rep.bbox_xyxy
            # Find label safely from bounding box mode if centroid falls outside concave flake
            g_lbl = int(g_labels[max(0, min(cy, canvas_h - 1)), max(0, min(cx, canvas_w - 1))])
            if g_lbl == 0:
                sub = g_labels[y0:y1, x0:x1]
                vals, cnts = np.unique(sub[sub > 0], return_counts=True)
                g_lbl = int(vals[int(np.argmax(cnts))]) if vals.size else 0

            owners: list[str] = []
            if g_lbl > 0:
                g_sub = g_labels[y0:y1, x0:x1] == g_lbl
                for tid, tx0, ty0, tm1 in tile_1l_regions:
                    th, tw = tm1.shape
                    ox0, oy0 = max(x0, tx0), max(y0, ty0)
                    ox1, oy1 = min(x1, tx0 + tw), min(y1, ty0 + th)
                    if ox1 <= ox0 or oy1 <= oy0:
                        continue
                    t_slice = tm1[oy0 - ty0 : oy1 - ty0, ox0 - tx0 : ox1 - tx0] > 0
                    g_slice = g_sub[oy0 - y0 : oy1 - y0, ox0 - x0 : ox1 - x0]
                    if np.any(t_slice & g_slice):
                        owners.append(tid)
            owners = sorted(set(owners))
            stitched_flakes.append(
                StitchedFlake(
                    report=rep,
                    source_tile_ids=owners,
                    crossed_seam=len(owners) > 1,
                )
            )

        return StitchedChipResult(
            canvas_hw=(canvas_h, canvas_w),
            rgb_canvas=rgb_canvas,
            mask_canvas=mask_canvas,
            contrast_canvas=contrast_canvas,
            obstacle_canvas=obstacle_union,
            flakes=stitched_flakes,
            raw_tile_1L_count=int(raw_tile_1l_count),
            dedup_global_1L_count=len(stitched_flakes),
            phase_correlations=phase_corrs,
            pixel_size_um=self.pixel_size_um,
            pixel_size_source=self.pixel_size_source,
        )
