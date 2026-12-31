"""Layer 3A: Inscribed clean device geometry (Corbino circle & rotated beam) and clearances."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from numba import njit

from src.preflight import PreflightResult
from src.terrace import CleanFlakeComponent, compute_component_cleanliness

NOMINAL_PIXEL_SIZE_UM = 0.25


def resolve_pixel_size(pixel_size_um: float | None = None) -> tuple[float, str]:
    """Return (pixel_size_um, pixel_size_source) clearly documenting nominal fallback."""
    if pixel_size_um is not None and float(pixel_size_um) > 0.0:
        return float(pixel_size_um), "metadata"
    return NOMINAL_PIXEL_SIZE_UM, "nominal_0.25um_px"


@dataclass
class DeviceSpec:
    """Target quantum-device fabrication footprint & bulk-graphite clearance specs."""

    min_beam_length_um: float = 4.0
    min_beam_width_um: float = 1.5
    min_corbino_diameter_um: float = 4.0
    min_bulk_clearance_um: float = 2.0


@dataclass
class InscribedCircle:
    """Largest inscribed circle (Corbino disk) inside a clean 1-Layer flake."""

    center_xy: tuple[float, float]
    radius_px: float
    radius_um: float
    diameter_um: float
    area_um2: float


@dataclass
class InscribedRectangle:
    """Largest inscribed rotated rectangle (Hall/device beam) inside a clean 1-Layer flake."""

    corners_xy: list[tuple[float, float]]
    center_xy: tuple[float, float]
    length_px: float
    width_px: float
    length_um: float
    width_um: float
    area_um2: float
    angle_deg: float


@dataclass
class FlakeMetrologyReport:
    """Full Layer 3A device-readiness report for a single clean 1-Layer flake."""

    flake_id: int
    tile_id: str
    area_px: int
    area_um2: float
    centroid_xy: tuple[float, float]
    bbox_xyxy: tuple[int, int, int, int]
    cleanliness_score: float
    inscribed_circle: InscribedCircle
    inscribed_beam: InscribedRectangle
    bulk_clearance_px: float
    bulk_clearance_um: float
    terrace_clearance_um: float
    meets_beam_spec: bool
    meets_corbino_spec: bool
    meets_clearance_spec: bool
    is_device_usable: bool
    usability_score: float
    bulk_clearance_vector_xy: tuple[tuple[float, float], tuple[float, float]] | None = None
    pixel_size_um: float = NOMINAL_PIXEL_SIZE_UM
    pixel_size_source: str = "nominal_0.25um_px"


@njit(cache=True)
def _largest_rect_in_binary_matrix(mat: np.ndarray) -> tuple[int, int, int, int, int]:
    """Exact monotonic-stack largest all-ones axis-aligned rectangle in binary matrix.

    Returns (best_area, x0, y0, x1_excl, y1_excl).
    """
    rows, cols = mat.shape
    heights = np.zeros(cols, dtype=np.int32)
    stack_idx = np.zeros(cols + 1, dtype=np.int32)
    stack_h = np.zeros(cols + 1, dtype=np.int32)

    best_area = 0
    best_x0 = 0
    best_y0 = 0
    best_x1 = 0
    best_y1 = 0

    for r in range(rows):
        for c in range(cols):
            if mat[r, c] > 0:
                heights[c] += 1
            else:
                heights[c] = 0

        top = 0
        for c in range(cols + 1):
            cur_h = heights[c] if c < cols else 0
            start = c
            while top > 0 and stack_h[top - 1] > cur_h:
                top -= 1
                h_val = stack_h[top]
                s_idx = stack_idx[top]
                area = h_val * (c - s_idx)
                if area > best_area:
                    best_area = area
                    best_x0 = s_idx
                    best_x1 = c
                    best_y1 = r + 1
                    best_y0 = r + 1 - h_val
                start = s_idx
            stack_idx[top] = start
            stack_h[top] = cur_h
            top += 1

    return best_area, best_x0, best_y0, best_x1, best_y1


def _tight_roi(mask_u8: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(mask_u8 > 0)
    if ys.size == 0:
        return None
    return int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1


def compute_max_inscribed_circle(
    mask_u8: np.ndarray,
    pixel_size_um: float = NOMINAL_PIXEL_SIZE_UM,
) -> InscribedCircle:
    """Compute exact largest inscribed circle via L2 distance transform on 1-px padded ROI."""
    roi = _tight_roi(mask_u8)
    if roi is None:
        return InscribedCircle((0.0, 0.0), 0.0, 0.0, 0.0, 0.0)

    y0, y1, x0, x1 = roi
    crop = (mask_u8[y0:y1, x0:x1] > 0).astype(np.uint8)
    padded = cv2.copyMakeBorder(crop, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    dist = cv2.distanceTransform(padded, cv2.DIST_L2, 5)
    _, max_val, _, max_loc = cv2.minMaxLoc(dist)

    # Subtract 1-px padding offset and add ROI origin
    cx = float(x0 + max_loc[0] - 1)
    cy = float(y0 + max_loc[1] - 1)
    r_px = float(max(max_val, 0.0))
    r_um = r_px * float(pixel_size_um)
    d_um = 2.0 * r_um
    area_um2 = math.pi * (r_um ** 2)
    return InscribedCircle(
        center_xy=(cx, cy),
        radius_px=r_px,
        radius_um=r_um,
        diameter_um=d_um,
        area_um2=area_um2,
    )


def _corners_inside_mask(corners_xy: np.ndarray, mask_bin: np.ndarray) -> bool:
    """Verify rectangle corners and interior sample points lie inside unrotated binary mask."""
    h, w = mask_bin.shape
    for px, py in corners_xy:
        ix = int(round(float(px)))
        iy = int(round(float(py)))
        if not (0 <= ix < w and 0 <= iy < h):
            return False
        if mask_bin[iy, ix] == 0:
            return False
    # Also check midpoints along edges and center
    center = corners_xy.mean(axis=0)
    samples = [center]
    for i in range(4):
        samples.append(0.5 * (corners_xy[i] + corners_xy[(i + 1) % 4]))
    for px, py in samples:
        ix = int(round(float(px)))
        iy = int(round(float(py)))
        if not (0 <= ix < w and 0 <= iy < h) or mask_bin[iy, ix] == 0:
            return False
    return True


def _verify_and_shrink_rect(
    corners_xy: np.ndarray,
    mask_bin: np.ndarray,
    max_shrink_px: int = 3,
) -> tuple[np.ndarray, float, float] | None:
    """Check containment; shrink slightly inward up to max_shrink_px if rounding hits boundary."""
    center = corners_xy.mean(axis=0)
    # Edge lengths from ordered rectangle vertices
    e0 = float(np.linalg.norm(corners_xy[1] - corners_xy[0]))
    e1 = float(np.linalg.norm(corners_xy[2] - corners_xy[1]))
    if e0 < 1.0 or e1 < 1.0:
        return None

    for shrink in range(max_shrink_px + 1):
        if shrink == 0:
            cand = corners_xy
            s_e0, s_e1 = e0, e1
        else:
            scale_0 = max((e0 - 2.0 * shrink) / e0, 0.0)
            scale_1 = max((e1 - 2.0 * shrink) / e1, 0.0)
            scale = min(scale_0, scale_1)
            if scale <= 0.1:
                return None
            cand = center + (corners_xy - center) * scale
            s_e0, s_e1 = e0 * scale, e1 * scale

        if _corners_inside_mask(cand, mask_bin):
            return cand, s_e0, s_e1
    return None


def compute_max_inscribed_rectangle(
    mask_u8: np.ndarray,
    pixel_size_um: float = NOMINAL_PIXEL_SIZE_UM,
    angle_step_deg: float = 10.0,
) -> InscribedRectangle:
    """Compute max inscribed rotated rectangle via monotonic stack over 0..170 deg."""
    roi = _tight_roi(mask_u8)
    if roi is None:
        return InscribedRectangle([], (0.0, 0.0), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    y0, y1, x0, x1 = roi
    crop = (mask_u8[y0:y1, x0:x1] > 0).astype(np.uint8)
    ch, cw = crop.shape
    diag = int(math.ceil(math.hypot(ch, cw))) + 4
    pad_y = (diag - ch) // 2
    pad_x = (diag - cw) // 2
    canvas = np.zeros((diag, diag), dtype=np.uint8)
    canvas[pad_y : pad_y + ch, pad_x : pad_x + cw] = crop

    full_bin = (mask_u8 > 0).astype(np.uint8)
    center_canvas = (diag / 2.0, diag / 2.0)

    best_area_px = 0.0
    best_corners: np.ndarray | None = None
    best_len_px = 0.0
    best_wid_px = 0.0
    best_angle_deg = 0.0

    angles = np.arange(0.0, 180.0, float(angle_step_deg))
    for ang in angles:
        rot_m = cv2.getRotationMatrix2D(center_canvas, float(ang), 1.0)
        rot_crop = cv2.warpAffine(
            canvas,
            rot_m,
            (diag, diag),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        area_int, rx0, ry0, rx1, ry1 = _largest_rect_in_binary_matrix(rot_crop)
        if area_int <= 0 or float(area_int) <= best_area_px:
            continue

        # Convert pixel-index rectangle bounds to continuous inset coordinates
        rx0_f = float(rx0)
        ry0_f = float(ry0)
        rx1_f = float(rx1 - 1)
        ry1_f = float(ry1 - 1)
        if rx1_f <= rx0_f or ry1_f <= ry0_f:
            continue

        pts_rot = np.array(
            [
                [rx0_f, ry0_f, 1.0],
                [rx1_f, ry0_f, 1.0],
                [rx1_f, ry1_f, 1.0],
                [rx0_f, ry1_f, 1.0],
            ],
            dtype=np.float64,
        )
        inv_m = cv2.invertAffineTransform(rot_m)
        pts_canvas = (inv_m @ pts_rot.T).T
        pts_full = pts_canvas + np.array([x0 - pad_x, y0 - pad_y], dtype=np.float64)

        verified = _verify_and_shrink_rect(pts_full, full_bin, max_shrink_px=3)
        if verified is None:
            continue
        cand_corners, e0, e1 = verified
        cand_area = e0 * e1
        if cand_area > best_area_px:
            best_area_px = cand_area
            best_corners = cand_corners
            if e0 >= e1:
                best_len_px, best_wid_px = e0, e1
                vec = cand_corners[1] - cand_corners[0]
            else:
                best_len_px, best_wid_px = e1, e0
                vec = cand_corners[2] - cand_corners[1]
            ang_deg = math.degrees(math.atan2(float(vec[1]), float(vec[0]))) % 180.0
            best_angle_deg = float(ang_deg)

    if best_corners is None:
        return InscribedRectangle([], (0.0, 0.0), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    px_um = float(pixel_size_um)
    c_xy = best_corners.mean(axis=0)
    len_um = best_len_px * px_um
    wid_um = best_wid_px * px_um
    return InscribedRectangle(
        corners_xy=[(float(p[0]), float(p[1])) for p in best_corners],
        center_xy=(float(c_xy[0]), float(c_xy[1])),
        length_px=float(best_len_px),
        width_px=float(best_wid_px),
        length_um=float(len_um),
        width_um=float(wid_um),
        area_um2=float(len_um * wid_um),
        angle_deg=best_angle_deg,
    )


def detect_bulk_obstacle_mask(
    rgb_u8: np.ndarray,
    preflight_result: PreflightResult,
    semantic_mask_u8: np.ndarray,
    min_obstacle_area_px: int = 50,
) -> np.ndarray:
    """Detect thick (>=3L) and unlabeled bright/dark bulk graphite optical obstacles."""
    del rgb_u8  # Contrast already computed from RGB float32 in Layer 1
    c_green = preflight_result.contrast_map[:, :, 1]
    raw = (
        (semantic_mask_u8 >= 3)
        | (np.abs(c_green) > 0.35)
        | (c_green < -0.25)
    )
    raw = raw & (semantic_mask_u8 != 1)
    raw_u8 = raw.astype(np.uint8)

    if not np.any(raw_u8):
        return raw_u8

    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(raw_u8, connectivity=8)
    clean = np.zeros_like(raw_u8)
    for lbl in range(1, n_lbl):
        if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_obstacle_area_px:
            clean[labels == lbl] = 1
    return clean


def _nearest_point_on_mask(
    start_xy: tuple[float, float],
    target_mask_u8: np.ndarray,
) -> tuple[float, float]:
    """Find closest nonzero pixel (x, y) in target_mask_u8 to start_xy."""
    ys, xs = np.nonzero(target_mask_u8 > 0)
    if ys.size == 0:
        return start_xy
    sx, sy = start_xy
    d2 = (xs.astype(np.float64) - sx) ** 2 + (ys.astype(np.float64) - sy) ** 2
    idx = int(np.argmin(d2))
    return (float(xs[idx]), float(ys[idx]))


def build_distance_to_mask(obstacle_mask_u8: np.ndarray) -> np.ndarray | None:
    """Return float32 Euclidean distance map to nonzero pixels of obstacle_mask_u8."""
    if not np.any(obstacle_mask_u8):
        return None
    inv = (obstacle_mask_u8 == 0).astype(np.uint8)
    return cv2.distanceTransform(inv, cv2.DIST_L2, 5)


def compute_clearances(
    device_footprint_u8: np.ndarray,
    bulk_obstacle_u8: np.ndarray,
    terrace_mask_u8: np.ndarray,
    pixel_size_um: float = NOMINAL_PIXEL_SIZE_UM,
    bulk_dist_map: np.ndarray | None = None,
    terrace_dist_map: np.ndarray | None = None,
) -> tuple[float, float, float, tuple[tuple[float, float], tuple[float, float]] | None]:
    """Compute (bulk_clearance_px, bulk_clearance_um, terrace_clearance_um, bulk_vector_xy)."""
    h, w = device_footprint_u8.shape
    cap_px = float(min(h, w))
    cap_um = cap_px * float(pixel_size_um)

    ys, xs = np.nonzero(device_footprint_u8 > 0)
    if ys.size == 0:
        return cap_px, cap_um, cap_um, None

    # Bulk obstacle clearance
    b_dist = bulk_dist_map if bulk_dist_map is not None else build_distance_to_mask(bulk_obstacle_u8)
    if b_dist is None:
        bulk_px = cap_px
        bulk_vec = None
    else:
        vals = b_dist[ys, xs]
        min_idx = int(np.argmin(vals))
        bulk_px = float(min(vals[min_idx], cap_px))
        start_xy = (float(xs[min_idx]), float(ys[min_idx]))
        end_xy = _nearest_point_on_mask(start_xy, bulk_obstacle_u8)
        bulk_vec = (start_xy, end_xy)

    # >= 2L terrace clearance
    t_dist = terrace_dist_map if terrace_dist_map is not None else build_distance_to_mask(terrace_mask_u8)
    if t_dist is None:
        terrace_px = cap_px
    else:
        terrace_px = float(min(float(np.min(t_dist[ys, xs])), cap_px))

    px_um = float(pixel_size_um)
    return bulk_px, bulk_px * px_um, terrace_px * px_um, bulk_vec


def _build_device_footprint(
    comp_mask_u8: np.ndarray,
    beam: InscribedRectangle,
    circle: InscribedCircle,
) -> np.ndarray:
    fp = np.zeros_like(comp_mask_u8)
    if beam.corners_xy:
        pts = np.round(np.asarray(beam.corners_xy, dtype=np.float64)).astype(np.int32)
        cv2.fillConvexPoly(fp, pts, 1)
    if circle.radius_px > 0.5:
        cx, cy = int(round(circle.center_xy[0])), int(round(circle.center_xy[1]))
        cv2.circle(fp, (cx, cy), max(1, int(round(circle.radius_px))), 1, -1)
    fp = fp & (comp_mask_u8 > 0).astype(np.uint8)
    return fp if np.any(fp) else (comp_mask_u8 > 0).astype(np.uint8)


def _compute_usability_score(
    beam: InscribedRectangle,
    circle: InscribedCircle,
    cleanliness_score: float,
    bulk_clearance_um: float,
    spec: DeviceSpec,
) -> float:
    """Transparent 0..100 score: 50% device area, 30% cleanliness, 20% bulk clearance."""
    target_beam_area = max(spec.min_beam_length_um * spec.min_beam_width_um, 1e-6)
    target_corb_area = max(math.pi * (spec.min_corbino_diameter_um / 2.0) ** 2, 1e-6)
    area_ratio = max(beam.area_um2 / target_beam_area, circle.area_um2 / target_corb_area)
    area_term = min(area_ratio / 2.0, 1.0)  # saturates smoothly at 2x target device area
    clean_term = float(np.clip(cleanliness_score, 0.0, 1.0))
    clear_term = min(max(bulk_clearance_um, 0.0) / max(2.0 * spec.min_bulk_clearance_um, 1e-6), 1.0)
    return float(round(100.0 * (0.50 * area_term + 0.30 * clean_term + 0.20 * clear_term), 2))


def analyze_tile_metrology(
    tile_id: str,
    rgb_u8: np.ndarray,
    clean_1L_components: list[CleanFlakeComponent] | None,
    refined_mask_u8: np.ndarray,
    preflight_result: PreflightResult,
    pixel_size_um: float | None = None,
    spec: DeviceSpec | None = None,
    sigma_ref: float = 0.035,
    min_area_px: int = 50,
    angle_step_deg: float = 10.0,
    precomputed_obstacle_mask: np.ndarray | None = None,
) -> list[FlakeMetrologyReport]:
    """Run full Layer 3A geometry + clearance analysis on all clean 1L flakes in a tile."""
    px_um, px_src = resolve_pixel_size(pixel_size_um)
    dev_spec = spec if spec is not None else DeviceSpec()

    mono_bin = (refined_mask_u8 == 1).astype(np.uint8)
    if not np.any(mono_bin):
        return []

    bulk_mask = (
        precomputed_obstacle_mask
        if precomputed_obstacle_mask is not None
        else detect_bulk_obstacle_mask(rgb_u8, preflight_result, refined_mask_u8)
    )
    terrace_mask = (refined_mask_u8 >= 2).astype(np.uint8)
    bulk_dist_map = build_distance_to_mask(bulk_mask)
    terrace_dist_map = build_distance_to_mask(terrace_mask)

    n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(mono_bin, connectivity=8)
    cmap = preflight_result.contrast_map

    # Match optional Layer 2B CleanFlakeComponent metadata by centroid/bbox proximity
    l2b_lookup = list(clean_1L_components) if clean_1L_components is not None else []
    reports: list[FlakeMetrologyReport] = []

    for lbl in range(1, n_lbl):
        area_px = int(stats[lbl, cv2.CC_STAT_AREA])
        if area_px < min_area_px:
            continue
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        w = int(stats[lbl, cv2.CC_STAT_WIDTH])
        h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        cx, cy = float(centroids[lbl, 0]), float(centroids[lbl, 1])

        comp_bool = labels == lbl
        comp_u8 = comp_bool.astype(np.uint8)

        # Cleanliness score: reuse matched Layer 2B component when available
        matched_score: float | None = None
        for comp in l2b_lookup:
            if abs(comp.centroid_xy[0] - cx) <= 2.0 and abs(comp.centroid_xy[1] - cy) <= 2.0 and comp.area_px == area_px:
                matched_score = float(comp.cleanliness_score)
                break
        if matched_score is None:
            _cstd, matched_score = compute_component_cleanliness(
                cmap[comp_bool], comp_bool, sigma_ref
            )

        circle = compute_max_inscribed_circle(comp_u8, pixel_size_um=px_um)
        beam = compute_max_inscribed_rectangle(
            comp_u8, pixel_size_um=px_um, angle_step_deg=angle_step_deg
        )
        footprint = _build_device_footprint(comp_u8, beam, circle)
        bulk_px, bulk_um, terrace_um, bulk_vec = compute_clearances(
            footprint,
            bulk_mask,
            terrace_mask,
            pixel_size_um=px_um,
            bulk_dist_map=bulk_dist_map,
            terrace_dist_map=terrace_dist_map,
        )

        meets_beam = bool(
            beam.length_um >= dev_spec.min_beam_length_um
            and beam.width_um >= dev_spec.min_beam_width_um
        )
        meets_corbino = bool(circle.diameter_um >= dev_spec.min_corbino_diameter_um)
        meets_clearance = bool(bulk_um >= dev_spec.min_bulk_clearance_um)
        is_usable = bool((meets_beam or meets_corbino) and meets_clearance)
        usability = _compute_usability_score(beam, circle, matched_score, bulk_um, dev_spec)

        reports.append(
            FlakeMetrologyReport(
                flake_id=0,
                tile_id=tile_id,
                area_px=area_px,
                area_um2=float(area_px * (px_um ** 2)),
                centroid_xy=(cx, cy),
                bbox_xyxy=(x, y, x + w, y + h),
                cleanliness_score=float(matched_score),
                inscribed_circle=circle,
                inscribed_beam=beam,
                bulk_clearance_px=float(bulk_px),
                bulk_clearance_um=float(bulk_um),
                terrace_clearance_um=float(terrace_um),
                meets_beam_spec=meets_beam,
                meets_corbino_spec=meets_corbino,
                meets_clearance_spec=meets_clearance,
                is_device_usable=is_usable,
                usability_score=usability,
                bulk_clearance_vector_xy=bulk_vec,
                pixel_size_um=px_um,
                pixel_size_source=px_src,
            )
        )

    reports.sort(key=lambda r: (-r.usability_score, -r.inscribed_beam.area_um2))
    for idx, rep in enumerate(reports, start=1):
        rep.flake_id = idx
    return reports
