"""Layer 3B: Marker-free bulk-landmark constellations, rigid relocalization & 3-zoom Finder Cards."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from src.metrology.geometry import FlakeMetrologyReport


@dataclass
class BulkLandmark:
    """Prominent bulk-graphite landmark visible under low-mag optics or SEM."""

    landmark_id: str
    centroid_xy: tuple[float, float]
    area_px: int
    area_um2: float
    bbox_xyxy: tuple[int, int, int, int]
    distance_px: float
    distance_um: float
    bearing_deg: float  # angle from landmark -> target 1L centroid in [-180, 180)


@dataclass
class ConstellationSignature:
    """Rotation-invariant bulk-landmark constellation anchoring a target 1-Layer flake."""

    flake_id: int
    tile_id: str
    target_centroid_xy: tuple[float, float]
    landmarks: list[BulkLandmark]
    pairwise_distances_um: list[float]
    internal_angles_deg: list[float]
    relocalization_ready: bool


def _bboxes_overlap(
    a: tuple[int, int, int, int], b: tuple[int, int, int, int]
) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def _wrap_angle_deg(angle_deg: float) -> float:
    return float(((angle_deg + 180.0) % 360.0) - 180.0)


def extract_constellation(
    flake_report: FlakeMetrologyReport,
    bulk_obstacle_mask_u8: np.ndarray,
    pixel_size_um: float = 0.25,
    min_landmark_area_px: int = 250,
    max_landmarks: int = 3,
    preferred_min_dist_px: float = 20.0,
    preferred_max_dist_px: float = 600.0,
) -> ConstellationSignature:
    """Extract nearest prominent bulk landmarks around a target 1L flake."""
    tx, ty = flake_report.centroid_xy
    target_bbox = flake_report.bbox_xyxy
    px_um = float(pixel_size_um)

    obs_bin = (bulk_obstacle_mask_u8 > 0).astype(np.uint8)
    candidates: list[tuple[float, float, float, int, tuple[int, int, int, int], float]] = []
    if np.any(obs_bin):
        n_lbl, _labels, stats, cents = cv2.connectedComponentsWithStats(obs_bin, connectivity=8)
        for lbl in range(1, n_lbl):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < min_landmark_area_px:
                continue
            x = int(stats[lbl, cv2.CC_STAT_LEFT])
            y = int(stats[lbl, cv2.CC_STAT_TOP])
            w = int(stats[lbl, cv2.CC_STAT_WIDTH])
            h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            bbox = (x, y, x + w, y + h)
            if _bboxes_overlap(bbox, target_bbox):
                continue
            lx, ly = float(cents[lbl, 0]), float(cents[lbl, 1])
            dist = math.hypot(tx - lx, ty - ly)
            if dist < preferred_min_dist_px:
                continue
            bearing = _wrap_angle_deg(math.degrees(math.atan2(ty - ly, tx - lx)))
            candidates.append((dist, lx, ly, area, bbox, bearing))

    # Prefer landmarks within [20, 600] px; fall back to closest global landmarks if fewer
    in_range = sorted([c for c in candidates if c[0] <= preferred_max_dist_px], key=lambda c: c[0])
    far_away = sorted([c for c in candidates if c[0] > preferred_max_dist_px], key=lambda c: c[0])
    chosen = (in_range + far_away)[:max_landmarks]

    landmarks: list[BulkLandmark] = []
    for idx, (dist, lx, ly, area, bbox, bearing) in enumerate(chosen, start=1):
        landmarks.append(
            BulkLandmark(
                landmark_id=f"L{idx}",
                centroid_xy=(lx, ly),
                area_px=int(area),
                area_um2=float(area * (px_um ** 2)),
                bbox_xyxy=bbox,
                distance_px=float(dist),
                distance_um=float(dist * px_um),
                bearing_deg=float(bearing),
            )
        )

    # Rotation-invariant pairwise triangle descriptors
    pairwise_um: list[float] = []
    angles_deg: list[float] = []
    k = len(landmarks)
    for i in range(k):
        for j in range(i + 1, k):
            ax, ay = landmarks[i].centroid_xy
            bx, by = landmarks[j].centroid_xy
            pairwise_um.append(float(math.hypot(bx - ax, by - ay) * px_um))

    if k == 3:
        pts = [np.asarray(lm.centroid_xy, dtype=np.float64) for lm in landmarks]
        for i in range(3):
            u = pts[(i + 1) % 3] - pts[i]
            v = pts[(i + 2) % 3] - pts[i]
            denom = float(np.linalg.norm(u) * np.linalg.norm(v))
            if denom > 1e-8:
                cos_a = float(np.clip(np.dot(u, v) / denom, -1.0, 1.0))
                angles_deg.append(float(math.degrees(math.acos(cos_a))))
            else:
                angles_deg.append(0.0)

    return ConstellationSignature(
        flake_id=flake_report.flake_id,
        tile_id=flake_report.tile_id,
        target_centroid_xy=(float(tx), float(ty)),
        landmarks=landmarks,
        pairwise_distances_um=pairwise_um,
        internal_angles_deg=angles_deg,
        relocalization_ready=bool(len(landmarks) >= 2),
    )


def _fit_proper_rigid_2d(
    src_pts: np.ndarray, dst_pts: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Fit proper 2D rigid transform (det(R) = +1, no reflections) src -> dst.

    Returns (R [2,2], t [2], rmse_px, theta_deg).
    """
    k = src_pts.shape[0]
    src_mean = src_pts.mean(axis=0)
    dst_mean = dst_pts.mean(axis=0)

    if k == 2:
        v_src = src_pts[1] - src_pts[0]
        v_dst = dst_pts[1] - dst_pts[0]
        ang_src = math.atan2(float(v_src[1]), float(v_src[0]))
        ang_dst = math.atan2(float(v_dst[1]), float(v_dst[0]))
        theta = ang_dst - ang_src
        c, s = math.cos(theta), math.sin(theta)
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    else:
        p_c = src_pts - src_mean
        q_c = dst_pts - dst_mean
        cov = p_c.T @ q_c
        u, _s, vt = np.linalg.svd(cov)
        rot = vt.T @ u.T
        if float(np.linalg.det(rot)) < 0.0:
            vt[-1, :] *= -1.0
            rot = vt.T @ u.T
        theta = math.atan2(float(rot[1, 0]), float(rot[0, 0]))

    t = dst_mean - (rot @ src_mean)
    pred = (src_pts @ rot.T) + t
    rmse = float(math.sqrt(np.mean(np.sum((pred - dst_pts) ** 2, axis=1))))
    theta_deg = _wrap_angle_deg(math.degrees(theta))
    return rot, t, rmse, theta_deg


def relocalize_target_from_constellation(
    signature: ConstellationSignature,
    observed_landmarks_xy: list[tuple[float, float]] | np.ndarray,
    pixel_size_um: float = 0.25,
    dist_tol_px: float = 8.0,
) -> tuple[tuple[float, float], float, float]:
    """Recover target 1L coordinates under arbitrary unknown 2D rotation + translation.

    Searches ordered K-tuples of observed landmarks, filters by pairwise distance
    consistency, and fits a proper 2D rigid transform (det(R) = +1).
    Returns ((pred_x, pred_y), landmark_fit_rmse_px, recovered_theta_deg).
    """
    del pixel_size_um
    k = len(signature.landmarks)
    if k < 2:
        raise ValueError(f"Constellation requires >= 2 landmarks for relocalization, got {k}.")
    obs = np.asarray(observed_landmarks_xy, dtype=np.float64)
    if obs.ndim != 2 or obs.shape[1] != 2 or obs.shape[0] < k:
        raise ValueError(f"Need at least {k} observed 2D landmarks, got shape {obs.shape}.")

    ref = np.asarray([lm.centroid_xy for lm in signature.landmarks], dtype=np.float64)
    ref_dists = [
        (i, j, float(np.linalg.norm(ref[j] - ref[i])))
        for i in range(k)
        for j in range(i + 1, k)
    ]

    def _search(use_filter: bool) -> tuple[np.ndarray, np.ndarray, float, float] | None:
        best_rmse = float("inf")
        best_sol = None
        for perm in itertools.permutations(range(obs.shape[0]), k):
            cand = obs[list(perm)]
            if use_filter:
                ok = True
                for i, j, d_ref in ref_dists:
                    d_obs = float(np.linalg.norm(cand[j] - cand[i]))
                    if abs(d_obs - d_ref) > dist_tol_px:
                        ok = False
                        break
                if not ok:
                    continue
            rot, t, rmse, theta_deg = _fit_proper_rigid_2d(ref, cand)
            if rmse < best_rmse:
                best_rmse = rmse
                best_sol = (rot, t, rmse, theta_deg)
        return best_sol

    sol = _search(use_filter=True)
    if sol is None:
        sol = _search(use_filter=False)
    assert sol is not None

    rot, t, rmse, theta_deg = sol
    target_ref = np.asarray(signature.target_centroid_xy, dtype=np.float64)
    pred_xy = (rot @ target_ref) + t
    return (float(pred_xy[0]), float(pred_xy[1])), float(rmse), float(theta_deg)


def _nice_scale_bar_um(view_width_um: float) -> float:
    """Choose a clean human-readable scale bar length (~20% of panel width)."""
    target = 0.20 * max(view_width_um, 1.0)
    candidates = [1, 2, 5, 10, 20, 25, 50, 100, 150, 200]
    best = min(candidates, key=lambda c: abs(c - target))
    return float(best)


def _draw_scale_bar(
    ax: plt.Axes,
    x_right: float,
    y_bottom: float,
    view_width_px: float,
    pixel_size_um: float,
) -> None:
    """Draw a high-contrast calibrated micron scale bar inside the bottom-right corner."""
    bar_um = _nice_scale_bar_um(view_width_px * pixel_size_um)
    bar_px = bar_um / pixel_size_um
    margin_x = 0.045 * view_width_px
    margin_y = 0.055 * (ax.get_ylim()[0] - ax.get_ylim()[1])
    x1 = x_right - margin_x
    x0 = x1 - bar_px
    y = y_bottom - margin_y

    ax.plot([x0, x1], [y, y], color="black", linewidth=5.2, solid_capstyle="butt", zorder=9)
    ax.plot([x0, x1], [y, y], color="white", linewidth=2.6, solid_capstyle="butt", zorder=10)
    ax.text(
        0.5 * (x0 + x1),
        y - 0.018 * (ax.get_ylim()[0] - ax.get_ylim()[1]),
        f"{bar_um:.0f} um",
        ha="center",
        va="bottom",
        fontsize=8.2,
        fontweight="bold",
        color="white",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#111111", edgecolor="none", alpha=0.72),
        zorder=11,
    )


def render_finder_card(
    rgb_u8: np.ndarray,
    refined_mask_u8: np.ndarray,
    bulk_obstacle_mask_u8: np.ndarray,
    flake_report: FlakeMetrologyReport,
    constellation: ConstellationSignature,
    output_path: Path | str,
    pixel_size_um: float = 0.25,
    pixel_size_source: str = "nominal_0.25um_px",
    rank_label: str | None = None,
) -> Path:
    """Render a cleanroom-grade 3-zoom Finder Card (150 DPI) with bottom metrology spec strip."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    h, w = rgb_u8.shape[:2]
    tx, ty = constellation.target_centroid_xy

    # --- Compute Mid-Mag ROI enclosing target 1L + all L1..L3 centroids ---
    xs_m = [tx, float(flake_report.bbox_xyxy[0]), float(flake_report.bbox_xyxy[2])]
    ys_m = [ty, float(flake_report.bbox_xyxy[1]), float(flake_report.bbox_xyxy[3])]
    for lm in constellation.landmarks:
        xs_m.extend([lm.centroid_xy[0], float(lm.bbox_xyxy[0]), float(lm.bbox_xyxy[2])])
        ys_m.extend([lm.centroid_xy[1], float(lm.bbox_xyxy[1]), float(lm.bbox_xyxy[3])])
    span_x = max(xs_m) - min(xs_m)
    span_y = max(ys_m) - min(ys_m)
    # Use a balanced rectangle matching a wide panel (~1.25 aspect) with generous margin
    pad_m = max(60.0, 0.20 * max(span_x, span_y))
    mw = min(float(w), max(320.0, span_x + 2.0 * pad_m))
    mh = min(float(h), max(280.0, span_y + 2.0 * pad_m))
    mcx = 0.5 * (min(xs_m) + max(xs_m))
    mcy = 0.5 * (min(ys_m) + max(ys_m))
    mx0 = int(round(max(0.0, min(mcx - mw / 2.0, w - mw))))
    my0 = int(round(max(0.0, min(mcy - mh / 2.0, h - mh))))
    mx1 = min(w, mx0 + int(round(mw)))
    my1 = min(h, my0 + int(round(mh)))

    # --- Compute High-Mag ROI tightly framing target 1L flake ---
    bx0, by0, bx1, by1 = flake_report.bbox_xyxy
    bw, bh = bx1 - bx0, by1 - by0
    h_side = min(max(180, int(round(1.95 * max(bw, bh)))), h, w)
    hx0 = max(0, min(int(round(tx - h_side / 2.0)), w - h_side))
    hy0 = max(0, min(int(round(ty - h_side / 2.0)), h - h_side))
    hx1, hy1 = hx0 + h_side, hy0 + h_side

    # Build figure with 3 image panels + dedicated bottom spec strip
    fig = plt.figure(figsize=(16.5, 7.6), dpi=150, facecolor="white")
    gs = gridspec.GridSpec(
        2, 3, height_ratios=[4.3, 1.05], width_ratios=[1.25, 1.0, 1.0],
        hspace=0.14, wspace=0.06, left=0.025, right=0.985, top=0.875, bottom=0.03,
    )
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])
    ax_spec = fig.add_subplot(gs[1, :])

    # --- Panel 1: Low-Mag Context (Full Tile) ---
    ax1.imshow(rgb_u8)
    zoom_rect = mpatches.Rectangle(
        (mx0, my0), mx1 - mx0, my1 - my0,
        facecolor="none", edgecolor="#FFFFFF", linestyle="--", linewidth=1.8, zorder=4,
    )
    ax1.add_patch(zoom_rect)
    ax1.scatter([tx], [ty], s=95, facecolor="none", edgecolor="#00E5FF", linewidth=2.2, zorder=6)
    ax1.plot([tx - 38, tx + 38], [ty, ty], color="#00E5FF", linewidth=1.2, zorder=5)
    ax1.plot([tx, tx], [ty - 38, ty + 38], color="#00E5FF", linewidth=1.2, zorder=5)
    for lm in constellation.landmarks:
        lx, ly = lm.centroid_xy
        ax1.scatter([lx], [ly], s=55, color="#FFEA00", edgecolor="black", linewidth=1.0, zorder=6)
        ax1.text(
            lx + 18, ly - 18, lm.landmark_id,
            fontsize=8.0, fontweight="bold", color="#111111",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFEA00", edgecolor="black", lw=0.6, alpha=0.92),
            zorder=7,
        )
    if constellation.landmarks:
        l1x, l1y = constellation.landmarks[0].centroid_xy
        ax1.annotate(
            "", xy=(tx, ty), xytext=(l1x, l1y),
            arrowprops=dict(arrowstyle="->", color="#00E5FF", lw=1.6, ls="--"),
            zorder=5,
        )
    ax1.set_xlim(0, w)
    ax1.set_ylim(h, 0)
    ax1.set_title(f"1. Low-Mag Context (Full {w}x{h} Tile)", fontsize=10.5, fontweight="bold", pad=6)
    _draw_scale_bar(ax1, w, h, float(w), pixel_size_um)

    # --- Panel 2: Mid-Mag Constellation ---
    rgb_mid = rgb_u8[my0:my1, mx0:mx1].copy()
    mask_mid = refined_mask_u8[my0:my1, mx0:mx1]
    obs_mid = bulk_obstacle_mask_u8[my0:my1, mx0:mx1]

    # Subtle cyan outline on target 1L and amber outlines on landmarks
    cnts_1l, _ = cv2.findContours((mask_mid == 1).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if cnts_1l:
        cv2.drawContours(rgb_mid, cnts_1l, -1, (0, 229, 255), thickness=2)
    cnts_obs, _ = cv2.findContours((obs_mid > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts_obs:
        cv2.drawContours(rgb_mid, cnts_obs, -1, (255, 200, 0), thickness=1)

    ax2.imshow(rgb_mid)
    tx_m, ty_m = tx - mx0, ty - my0
    ax2.scatter([tx_m], [ty_m], s=70, facecolor="#00E5FF", edgecolor="black", linewidth=1.0, zorder=6)
    ax2.text(
        tx_m, ty_m + 0.04 * (my1 - my0), "1L",
        ha="center", va="top", fontsize=7.6, fontweight="bold", color="#111111",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#00E5FF", edgecolor="black", lw=0.6),
        zorder=7,
    )

    # Draw subtle landmark triangle edges
    lms = constellation.landmarks
    for i in range(len(lms)):
        for j in range(i + 1, len(lms)):
            ax2.plot(
                [lms[i].centroid_xy[0] - mx0, lms[j].centroid_xy[0] - mx0],
                [lms[i].centroid_xy[1] - my0, lms[j].centroid_xy[1] - my0],
                color="#FFD54F", linestyle=":", linewidth=1.3, alpha=0.85, zorder=4,
            )

    for lm in lms:
        lx_m, ly_m = lm.centroid_xy[0] - mx0, lm.centroid_xy[1] - my0
        ax2.plot([lx_m, tx_m], [ly_m, ty_m], color="#00E5FF", linestyle="--", linewidth=1.5, alpha=0.92, zorder=5)
        ax2.scatter([lx_m], [ly_m], s=65, color="#FFEA00", edgecolor="black", linewidth=1.0, zorder=6)
        ax2.text(
            lx_m, ly_m - 0.032 * (my1 - my0), lm.landmark_id,
            ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#111111",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#FFEA00", edgecolor="black", lw=0.6),
            zorder=8,
        )
        mid_x, mid_y = 0.5 * (lx_m + tx_m), 0.5 * (ly_m + ty_m)
        ax2.text(
            mid_x, mid_y, f"{lm.distance_um:.1f} um",
            ha="center", va="center", fontsize=6.9, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.13", facecolor="#006064", edgecolor="none", alpha=0.84),
            zorder=7,
        )

    ax2.set_xlim(0, mx1 - mx0)
    ax2.set_ylim(my1 - my0, 0)
    lm_word = "Landmark" if len(lms) == 1 else "Landmarks"
    ax2.set_title(f"2. Mid-Mag Constellation ({len(lms)} Bulk {lm_word})", fontsize=10.5, fontweight="bold", pad=6)
    _draw_scale_bar(ax2, float(mx1 - mx0), float(my1 - my0), float(mx1 - mx0), pixel_size_um)

    # --- Panel 3: High-Mag Device Blueprint ---
    rgb_hi = rgb_u8[hy0:hy1, hx0:hx1].copy()
    mask_hi = refined_mask_u8[hy0:hy1, hx0:hx1]
    ov = rgb_hi.astype(np.float32)
    m1_hi = mask_hi == 1
    ov[m1_hi] = 0.72 * ov[m1_hi] + 0.28 * np.array([0, 229, 255], dtype=np.float32)
    rgb_hi = np.clip(ov, 0, 255).astype(np.uint8)
    cnts_hi, _ = cv2.findContours(m1_hi.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if cnts_hi:
        cv2.drawContours(rgb_hi, cnts_hi, -1, (0, 229, 255), thickness=2)

    ax3.imshow(rgb_hi)
    beam = flake_report.inscribed_beam
    if beam.corners_xy:
        pts = np.asarray(beam.corners_xy, dtype=np.float64) - np.array([hx0, hy0])
        ax3.add_patch(mpatches.Polygon(pts, closed=True, facecolor="none", edgecolor="#76FF03", linewidth=2.3, zorder=5))
        ax3.text(
            beam.center_xy[0] - hx0, beam.center_xy[1] - hy0,
            f"{beam.length_um:.1f}x{beam.width_um:.1f} um",
            ha="center", va="center", fontsize=7.8, fontweight="bold", color="#111111",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="#76FF03", edgecolor="none", alpha=0.90),
            zorder=7,
        )

    circ = flake_report.inscribed_circle
    if circ.radius_px > 0.5:
        ccx, ccy = circ.center_xy[0] - hx0, circ.center_xy[1] - hy0
        ax3.add_patch(mpatches.Circle((ccx, ccy), radius=circ.radius_px, facecolor="none", edgecolor="#FF4081", ls="--", lw=2.0, zorder=6))
        ax3.text(
            ccx, max(10.0, ccy - circ.radius_px - 6.0),
            f"D={circ.diameter_um:.1f} um",
            ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#C2185B", edgecolor="none", alpha=0.90),
            zorder=7,
        )

    if flake_report.bulk_clearance_vector_xy is not None:
        (sx, sy), (ex, ey) = flake_report.bulk_clearance_vector_xy
        sx_c, sy_c, ex_c, ey_c = sx - hx0, sy - hy0, ex - hx0, ey - hy0
        if 0 <= ex_c < h_side and 0 <= ey_c < h_side:
            ax3.annotate("", xy=(ex_c, ey_c), xytext=(sx_c, sy_c), arrowprops=dict(arrowstyle="<->", color="#FFEA00", lw=1.8), zorder=6)
            ax3.text(
                0.5 * (sx_c + ex_c), 0.5 * (sy_c + ey_c),
                f"clr={flake_report.bulk_clearance_um:.1f} um",
                ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#111111",
                bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFEA00", edgecolor="none", alpha=0.92),
                zorder=8,
            )

    ax3.set_xlim(0, h_side)
    ax3.set_ylim(h_side, 0)
    ax3.set_title("3. High-Mag Device Blueprint", fontsize=10.5, fontweight="bold", pad=6)
    _draw_scale_bar(ax3, float(h_side), float(h_side), float(h_side), pixel_size_um)

    for ax in (ax1, ax2, ax3):
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#333333")
            sp.set_linewidth(1.0)

    # --- Bottom Spec Strip ---
    ax_spec.set_xlim(0, 1)
    ax_spec.set_ylim(0, 1)
    ax_spec.axis("off")
    badge_color = "#2E7D32" if flake_report.is_device_usable else "#C62828"
    badge_text = "SPEC PASS" if flake_report.is_device_usable else "SPEC FAIL"

    ax_spec.add_patch(
        mpatches.FancyBboxPatch(
            (0.0, 0.04), 1.0, 0.92, boxstyle="round,pad=0.01,rounding_size=0.015",
            facecolor="#F4F6F8", edgecolor="#B0BEC5", linewidth=1.2,
        )
    )
    ax_spec.add_patch(
        mpatches.FancyBboxPatch(
            (0.875, 0.25), 0.108, 0.50, boxstyle="round,pad=0.008,rounding_size=0.012",
            facecolor=badge_color, edgecolor="none",
        )
    )
    ax_spec.text(0.929, 0.50, badge_text, ha="center", va="center", fontsize=11.0, fontweight="bold", color="white")

    r_lbl = f"{rank_label}  |  " if rank_label else ""
    col1 = (
        f"{r_lbl}Tile: {flake_report.tile_id[:12]}..   Flake #{flake_report.flake_id}\n"
        f"Usability Score: {flake_report.usability_score:.1f} / 100   |   Cleanliness: {flake_report.cleanliness_score:.3f}\n"
        f"Clean 1L Area: {flake_report.area_um2:.1f} um^2 ({flake_report.area_px} px)"
    )
    col2 = (
        f"Inscribed Beam: {beam.length_um:.2f} x {beam.width_um:.2f} um ({beam.area_um2:.1f} um^2, {beam.angle_deg:.0f} deg)\n"
        f"Inscribed Corbino: D = {circ.diameter_um:.2f} um ({circ.area_um2:.1f} um^2)\n"
        f"Bulk Clr: {flake_report.bulk_clearance_um:.1f} um   |   >=2L Terrace Clr: {flake_report.terrace_clearance_um:.1f} um"
    )
    if lms:
        l1 = lms[0]
        tri_s = ", ".join(f"{d:.1f}" for d in constellation.pairwise_distances_um) if constellation.pairwise_distances_um else "N/A"
        nav_line = f"L1 -> 1L Polar Vector: {l1.distance_um:.2f} um @ {l1.bearing_deg:+.1f} deg"
        tri_line = f"Constellation ({len(lms)}L) Sides: [{tri_s}] um"
    else:
        nav_line = "L1 -> 1L Polar Vector: N/A"
        tri_line = "Constellation: insufficient bulk landmarks"
    col3 = (
        f"{nav_line}\n"
        f"{tri_line}\n"
        f"Scale: {pixel_size_um:.2f} um/px ({pixel_size_source})"
    )

    ax_spec.text(0.018, 0.50, col1, ha="left", va="center", fontsize=9.1, linespacing=1.45, color="#1A202C", family="monospace")
    ax_spec.text(0.325, 0.50, col2, ha="left", va="center", fontsize=9.1, linespacing=1.45, color="#1A202C", family="monospace")
    ax_spec.text(0.625, 0.50, col3, ha="left", va="center", fontsize=8.8, linespacing=1.45, color="#1A202C", family="monospace")

    title_prefix = f"{rank_label} — " if rank_label else ""
    fig.suptitle(
        f"{title_prefix}Marker-Free 3-Zoom Cleanroom Finder Card  |  "
        f"{flake_report.tile_id[:12]}.. (Flake #{flake_report.flake_id}, Usability {flake_report.usability_score:.1f})",
        fontsize=13.2,
        fontweight="bold",
        y=0.955,
    )
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
