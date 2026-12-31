"""Day 6 verification: Layer 3A Overlap Stitcher stress test, Table C inscribed beam
metrology on Real_GrapheneH/test (59 Touching-1L tiles), and visual geometry overlays.

Outputs:
    - results/metrology/layer3a_metrics.json
    - results/metrology/layer3a_geometry_overlays.png (150 DPI, 2x3 grid)
"""

from __future__ import annotations

import gc
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.adapters import ScanTile, ZenodoMaskTerialAdapter
from src.detectors import BaseDetector, MaskTerialDetector, UnetFlakeDetector
from src.metrology import (
    DeviceSpec,
    FlakeMetrologyReport,
    NOMINAL_PIXEL_SIZE_UM,
    OverlapTileStitcher,
    TilePlacement,
    analyze_tile_metrology,
    detect_bulk_obstacle_mask,
    resolve_pixel_size,
)
from src.preflight import OpticalPreflightGate, PreflightResult
from src.terrace import SubFlakeTerraceDecomposer, TerraceCalibrator

SEED = 42
PROFILE_PATH = REPO_ROOT / "weights" / "terrace" / "terrace_profile_graphene_h.json"
UNET_CKPT_PATH = REPO_ROOT / "weights" / "unet" / "best.pth"
OUT_DIR = REPO_ROOT / "results" / "metrology"
OUT_JSON = OUT_DIR / "layer3a_metrics.json"
OUT_FIG = OUT_DIR / "layer3a_geometry_overlays.png"


def find_touching_1L_tiles(
    adapter: ZenodoMaskTerialAdapter,
    tiles: list[ScanTile],
    radius_px: int = 5,
    min_area_px: int = 50,
) -> list[ScanTile]:
    ksize = 2 * radius_px + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    out: list[ScanTile] = []
    for tile in tqdm(tiles, desc="Finding touching-1L test tiles", leave=False):
        gt = adapter.load_tile_mask(tile)
        if gt is None:
            continue
        mono = (gt == 1).astype(np.uint8)
        thicker = (gt >= 2).astype(np.uint8)
        if not (np.any(mono) and np.any(thicker)):
            continue
        dil = cv2.dilate(thicker, kernel, iterations=1)
        n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(mono, connectivity=8)
        adj = set(np.unique(lbls[dil > 0]).tolist()) - {0}
        if any(int(stats[l, cv2.CC_STAT_AREA]) >= min_area_px for l in adj):
            out.append(tile)
    out.sort(key=lambda t: t.tile_id)
    return out


def run_overlap_stitcher_stress_test(
    adapter: ZenodoMaskTerialAdapter,
    test_tiles: list[ScanTile],
    gate: OpticalPreflightGate,
    spec: DeviceSpec,
    sigma_ref: float,
) -> dict[str, Any]:
    """Synthetic 2x2 overlapping grid stress test proving zero double-counting & <2% geometry error."""
    print("\n=== Part A: Overlap Tile Stitcher Stress Test (3 real large 1L tiles) ===")
    px_um, px_src = resolve_pixel_size(None)

    # Find interior 1L flakes with area >= 2,000 px
    candidates: list[tuple[int, ScanTile, float, float]] = []
    for tile in sorted(test_tiles, key=lambda t: t.tile_id):
        gt = adapter.load_tile_mask(tile)
        if gt is None or not np.any(gt == 1):
            continue
        h, w = gt.shape
        n_lbl, _lbls, stats, cents = cv2.connectedComponentsWithStats((gt == 1).astype(np.uint8), connectivity=8)
        for lbl in range(1, n_lbl):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            cx, cy = float(cents[lbl, 0]), float(cents[lbl, 1])
            if area >= 2000 and 240 <= cy <= h - 240 and 320 <= cx <= w - 320:
                candidates.append((area, tile, cx, cy))
                break

    if len(candidates) < 3:
        raise RuntimeError(f"Expected >= 3 large interior 1L tiles, found {len(candidates)}")

    rng = random.Random(SEED)
    picked = sorted(rng.sample(candidates, 3), key=lambda x: x[1].tile_id)
    stitcher = OverlapTileStitcher(
        pixel_size_um=px_um,
        spec=spec,
        min_area_px=50,
        angle_step_deg=10.0,
        sigma_ref=sigma_ref,
        verify_phase_correlation=True,
    )

    test_rows = []
    all_passed = True

    for area_ref_hint, tile, cx, cy in picked:
        rgb = adapter.load_tile_image(tile)
        gt = adapter.load_tile_mask(tile)
        assert gt is not None
        h, w = gt.shape
        pf = gate.run(rgb)
        obs = detect_bulk_obstacle_mask(rgb, pf, gt)

        # Unsplit full-tile GT reference metrology
        ref_reports = analyze_tile_metrology(
            tile_id=tile.tile_id,
            rgb_u8=rgb,
            clean_1L_components=None,
            refined_mask_u8=gt,
            preflight_result=pf,
            pixel_size_um=px_um,
            spec=spec,
            sigma_ref=sigma_ref,
            precomputed_obstacle_mask=obs,
        )
        # Match target flake closest to (cx, cy)
        ref_target = min(
            ref_reports,
            key=lambda r: (r.centroid_xy[0] - cx) ** 2 + (r.centroid_xy[1] - cy) ** 2,
        )

        # Construct 2x2 overlapping grid (15% overlap) with seams centered ON (cx, cy)
        ov_x = int(round(0.15 * w * 0.5))  # half-overlap on each side of seam
        ov_y = int(round(0.15 * h * 0.5))
        sx = int(round(cx))
        sy = int(round(cy))
        # Ensure minimum tile dimensions
        sx = max(200, min(sx, w - 200))
        sy = max(200, min(sy, h - 200))

        x_ranges = [(0, min(w, sx + ov_x)), (max(0, sx - ov_x), w)]
        y_ranges = [(0, min(h, sy + ov_y)), (max(0, sy - ov_y), h)]

        placements: list[TilePlacement] = []
        for r_i, (y0, y1) in enumerate(y_ranges):
            for c_i, (x0, x1) in enumerate(x_ranges):
                placements.append(
                    TilePlacement(
                        tile_id=f"{tile.tile_id[:8]}_r{r_i}c{c_i}",
                        x0=x0,
                        y0=y0,
                        rgb_u8=rgb[y0:y1, x0:x1].copy(),
                        refined_mask_u8=gt[y0:y1, x0:x1].copy(),
                        contrast_map_f32=pf.contrast_map[y0:y1, x0:x1].copy(),
                        obstacle_mask_u8=obs[y0:y1, x0:x1].copy(),
                    )
                )

        stitched = stitcher.stitch(placements)
        st_target = min(
            stitched.flakes,
            key=lambda sf: (sf.report.centroid_xy[0] - cx) ** 2 + (sf.report.centroid_xy[1] - cy) ** 2,
        )

        area_err_pct = 100.0 * abs(st_target.report.area_px - ref_target.area_px) / max(ref_target.area_px, 1)
        beam_err_pct = (
            100.0 * abs(st_target.report.inscribed_beam.area_um2 - ref_target.inscribed_beam.area_um2)
            / max(ref_target.inscribed_beam.area_um2, 1e-6)
        )
        corb_err_pct = (
            100.0 * abs(st_target.report.inscribed_circle.diameter_um - ref_target.inscribed_circle.diameter_um)
            / max(ref_target.inscribed_circle.diameter_um, 1e-6)
        )
        max_shift = max(
            (max(abs(pc["dx_px"]), abs(pc["dy_px"])) for pc in stitched.phase_correlations),
            default=0.0,
        )

        count_ok = stitched.dedup_global_1L_count == len(ref_reports)
        seam_ok = bool(st_target.crossed_seam)
        geom_ok = (area_err_pct < 2.0) and (beam_err_pct < 2.0) and (corb_err_pct < 2.0)
        passed = bool(count_ok and seam_ok and geom_ok)
        all_passed = all_passed and passed

        row = {
            "tile_id": tile.tile_id,
            "target_centroid_xy": [round(cx, 1), round(cy, 1)],
            "ref_1L_count": len(ref_reports),
            "raw_subtile_1L_count": stitched.raw_tile_1L_count,
            "dedup_global_1L_count": stitched.dedup_global_1L_count,
            "crossed_seam": seam_ok,
            "source_tiles": st_target.source_tile_ids,
            "ref_area_px": ref_target.area_px,
            "stitched_area_px": st_target.report.area_px,
            "area_err_pct": round(area_err_pct, 4),
            "ref_beam_area_um2": round(ref_target.inscribed_beam.area_um2, 4),
            "stitched_beam_area_um2": round(st_target.report.inscribed_beam.area_um2, 4),
            "beam_err_pct": round(beam_err_pct, 4),
            "ref_corbino_diam_um": round(ref_target.inscribed_circle.diameter_um, 4),
            "stitched_corbino_diam_um": round(st_target.report.inscribed_circle.diameter_um, 4),
            "corbino_err_pct": round(corb_err_pct, 4),
            "max_phase_corr_shift_px": round(max_shift, 4),
            "passed": passed,
        }
        test_rows.append(row)
        print(
            f"  {tile.tile_id[:10]}.. | ref={len(ref_reports)} raw={stitched.raw_tile_1L_count} "
            f"dedup={stitched.dedup_global_1L_count} | seam={seam_ok} ({len(st_target.source_tile_ids)} tiles) | "
            f"err(area={area_err_pct:.2f}%, beam={beam_err_pct:.2f}%, corb={corb_err_pct:.2f}%) | "
            f"max_shift={max_shift:.2f}px | {'PASS' if passed else 'FAIL'}"
        )

    assert all_passed, "One or more OverlapTileStitcher stress tests failed!"
    return {
        "pixel_size_um": px_um,
        "pixel_size_source": px_src,
        "all_passed": all_passed,
        "tiles": test_rows,
    }


def _evaluate_reports_purity(
    reports: list[FlakeMetrologyReport],
    mask_map_by_tile: dict[str, np.ndarray],
    gt_by_tile: dict[str, np.ndarray],
) -> dict[str, Any]:
    total = len(reports)
    usable = [r for r in reports if r.is_device_usable]
    n_usable = len(usable)
    beam_areas = [r.inscribed_beam.area_um2 for r in reports]
    usable_beam_areas = [r.inscribed_beam.area_um2 for r in usable]
    corb_diams = [r.inscribed_circle.diameter_um for r in reports]
    bulk_clrs = [r.bulk_clearance_um for r in reports]
    scores = [r.usability_score for r in reports]

    # Check GT purity of usable flakes (overlaps GT 1L and has <50 px overlap with GT >=2L)
    pure_usable = 0
    for r in usable:
        gt = gt_by_tile[r.tile_id]
        pr = mask_map_by_tile[r.tile_id]
        x0, y0, x1, y1 = r.bbox_xyxy
        pr_sub = pr[y0:y1, x0:x1] == 1
        gt_sub = gt[y0:y1, x0:x1]
        ov_1l = int(np.sum(pr_sub & (gt_sub == 1)))
        ov_2p = int(np.sum(pr_sub & (gt_sub >= 2)))
        if ov_1l > 0 and ov_2p < 50:
            pure_usable += 1

    return {
        "total_1L_flakes": total,
        "device_usable_1L_count": n_usable,
        "beam_spec_pass_count": sum(1 for r in reports if r.meets_beam_spec),
        "corbino_spec_pass_count": sum(1 for r in reports if r.meets_corbino_spec),
        "clearance_spec_pass_count": sum(1 for r in reports if r.meets_clearance_spec),
        "mean_beam_area_um2_all": float(np.mean(beam_areas)) if beam_areas else 0.0,
        "mean_usable_beam_area_um2": float(np.mean(usable_beam_areas)) if usable_beam_areas else 0.0,
        "total_usable_beam_area_um2": float(np.sum(usable_beam_areas)) if usable_beam_areas else 0.0,
        "mean_corbino_diameter_um": float(np.mean(corb_diams)) if corb_diams else 0.0,
        "mean_bulk_clearance_um": float(np.mean(bulk_clrs)) if bulk_clrs else 0.0,
        "mean_usability_score": float(np.mean(scores)) if scores else 0.0,
        "pure_usable_count": int(pure_usable),
        "usable_gt_purity_pct": float(100.0 * pure_usable / n_usable) if n_usable > 0 else 0.0,
    }


def save_geometry_overlay_grid(
    top_reports: list[FlakeMetrologyReport],
    rgb_by_id: dict[str, np.ndarray],
    mask_by_id: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Save 2x3 visual proof grid of Top-6 real 1L flakes from MaskTerial + Layer 2B."""
    n = len(top_reports)
    rows, cols = 2, 3
    fig, axes = plt.subplots(rows, cols, figsize=(16.5, 10.6), dpi=150)
    flat_axes = axes.ravel()

    for idx in range(rows * cols):
        ax = flat_axes[idx]
        if idx >= n:
            ax.axis("off")
            continue
        rep = top_reports[idx]
        rgb = rgb_by_id[rep.tile_id]
        mask = mask_by_id[rep.tile_id]
        h, w = mask.shape

        bx0, by0, bx1, by1 = rep.bbox_xyxy
        bw, bh = bx1 - bx0, by1 - by0
        cx, cy = rep.centroid_xy
        # Include bulk clearance vector endpoint inside crop if close
        pad_base = max(140, int(round(1.9 * max(bw, bh))))
        side = min(max(220, pad_base), h, w)
        x0 = max(0, min(int(round(cx - side / 2.0)), w - side))
        y0 = max(0, min(int(round(cy - side / 2.0)), h - side))
        x1, y1 = x0 + side, y0 + side

        crop = rgb[y0:y1, x0:x1].copy()
        m_crop = mask[y0:y1, x0:x1]

        # Subtle cyan tint on 1L pixels + crisp cyan contour
        overlay = crop.astype(np.float32)
        m1 = m_crop == 1
        cyan = np.array([0, 229, 255], dtype=np.float32)
        overlay[m1] = 0.72 * overlay[m1] + 0.28 * cyan
        vis = np.clip(overlay, 0, 255).astype(np.uint8)
        cnts, _ = cv2.findContours(m1.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if cnts:
            cv2.drawContours(vis, cnts, -1, (0, 229, 255), thickness=2)

        ax.imshow(vis)

        # Max inscribed rotated beam rectangle (lime green)
        if rep.inscribed_beam.corners_xy:
            pts = np.asarray(rep.inscribed_beam.corners_xy, dtype=np.float64) - np.array([x0, y0])
            poly = mpatches.Polygon(
                pts, closed=True, facecolor="none", edgecolor="#76FF03", linewidth=2.2, zorder=4
            )
            ax.add_patch(poly)
            bcx, bcy = rep.inscribed_beam.center_xy[0] - x0, rep.inscribed_beam.center_xy[1] - y0
            ax.text(
                bcx, bcy,
                f"{rep.inscribed_beam.length_um:.1f}x{rep.inscribed_beam.width_um:.1f} um",
                ha="center", va="center", fontsize=7.8, fontweight="bold", color="#111111",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#76FF03", edgecolor="none", alpha=0.88),
                zorder=6,
            )

        # Max inscribed Corbino circle (magenta dashed)
        if rep.inscribed_circle.radius_px > 0.5:
            ccx = rep.inscribed_circle.center_xy[0] - x0
            ccy = rep.inscribed_circle.center_xy[1] - y0
            circ = mpatches.Circle(
                (ccx, ccy),
                radius=rep.inscribed_circle.radius_px,
                facecolor="none",
                edgecolor="#FF4081",
                linestyle="--",
                linewidth=2.0,
                zorder=5,
            )
            ax.add_patch(circ)
            ax.text(
                ccx, max(12.0, ccy - rep.inscribed_circle.radius_px - 6.0),
                f"D={rep.inscribed_circle.diameter_um:.1f} um",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.16", facecolor="#C2185B", edgecolor="none", alpha=0.88),
                zorder=6,
            )

        # Bulk-graphite clearance vector (yellow arrow)
        if rep.bulk_clearance_vector_xy is not None:
            (sx, sy), (ex, ey) = rep.bulk_clearance_vector_xy
            sx_c, sy_c = sx - x0, sy - y0
            ex_c, ey_c = ex - x0, ey - y0
            if 0 <= ex_c < side and 0 <= ey_c < side:
                ax.annotate(
                    "",
                    xy=(ex_c, ey_c),
                    xytext=(sx_c, sy_c),
                    arrowprops=dict(arrowstyle="<->", color="#FFEA00", lw=1.8),
                    zorder=5,
                )
                mx, my = 0.5 * (sx_c + ex_c), 0.5 * (sy_c + ey_c)
                ax.text(
                    mx, my,
                    f"clr={rep.bulk_clearance_um:.1f} um",
                    ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#111111",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="#FFEA00", edgecolor="none", alpha=0.90),
                    zorder=7,
                )

        badge = "PASS" if rep.is_device_usable else "FAIL"
        ax.set_title(
            f"#{idx+1} | {rep.tile_id[:8]}.. | Score={rep.usability_score:.1f} [{badge}]\n"
            f"Clean={rep.cleanliness_score:.2f} | Area={rep.area_um2:.1f} um^2 | clr={rep.bulk_clearance_um:.1f} um",
            fontsize=9.1,
            pad=6,
        )
        ax.set_xlim(0, side)
        ax.set_ylim(side, 0)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#2E7D32" if rep.is_device_usable else "#B71C1C")
            spine.set_linewidth(1.5)

    handles = [
        mpatches.Patch(facecolor="#00E5FF", edgecolor="#00E5FF", alpha=0.6, label="Clean 1-Layer contour"),
        mlines.Line2D([], [], color="#76FF03", linewidth=2.5, label="Max inscribed beam (L x W um)"),
        mlines.Line2D([], [], color="#FF4081", linewidth=2.2, linestyle="--", label="Max inscribed Corbino circle (D um)"),
        mlines.Line2D([], [], color="#FFEA00", linewidth=2.2, label="Bulk-graphite clearance vector (clr um)"),
    ]
    fig.suptitle(
        "Layer 3A Inscribed Device Geometry & Bulk-Graphite Clearance — Top-6 Real 1L Candidates\n"
        f"(MaskTerial + Layer 2B, Real_GrapheneH/test Touching-1L subset, nominal {NOMINAL_PIXEL_SIZE_UM:.2f} um/px)",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.916),
        ncol=4,
        frameon=True,
        facecolor="#F8F9FA",
        edgecolor="#CCCCCC",
        fontsize=9.5,
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.815, bottom=0.02, wspace=0.05, hspace=0.25)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _build_detector(det_name: str) -> BaseDetector:
    if det_name == "MaskTerial":
        return MaskTerialDetector(device="cuda")
    if det_name == "Unet-GPU-AMP":
        return UnetFlakeDetector(UNET_CKPT_PATH, device="cuda", use_amp=True)
    raise ValueError(f"Unknown detector: {det_name}")


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    adapter = ZenodoMaskTerialAdapter()
    gate = OpticalPreflightGate()
    profile = TerraceCalibrator.load(PROFILE_PATH)
    sigma_ref = float(profile["sigma_ref"])
    decomposer = SubFlakeTerraceDecomposer(profile, preflight_gate=gate)
    spec = DeviceSpec()
    px_um, px_src = resolve_pixel_size(None)

    scan_te = adapter.load_scan("Real_GrapheneH", subset="test")

    # Part A: Synthetic 2x2 overlap stitcher stress test
    stitch_res = run_overlap_stitcher_stress_test(adapter, scan_te.tiles, gate, spec, sigma_ref)

    # Part B: Real flake metrology & Table C on 59 Touching-1L test tiles
    touching_tiles = find_touching_1L_tiles(adapter, scan_te.tiles)
    print(f"\n=== Part B: Real Flake Metrology on {len(touching_tiles)} Touching-1L test tiles ===")

    rgb_by_id: dict[str, np.ndarray] = {}
    gt_by_id: dict[str, np.ndarray] = {}
    pf_by_id: dict[str, PreflightResult] = {}
    for t in tqdm(touching_tiles, desc="Layer 1 preflight (59 tiles)"):
        rgb = adapter.load_tile_image(t)
        gt = adapter.load_tile_mask(t)
        assert gt is not None
        rgb_by_id[t.tile_id] = rgb
        gt_by_id[t.tile_id] = gt
        pf_by_id[t.tile_id] = gate.run(rgb)

    table_c: dict[str, Any] = {}
    mt_on_reports: list[FlakeMetrologyReport] = []
    mt_on_masks: dict[str, np.ndarray] = {}

    for det_name in ("MaskTerial", "Unet-GPU-AMP"):
        print(f"\n--- Running {det_name} (OFF vs ON Layer 2B) ---")
        det = _build_detector(det_name)
        off_reports: list[FlakeMetrologyReport] = []
        on_reports: list[FlakeMetrologyReport] = []
        off_masks: dict[str, np.ndarray] = {}
        on_masks: dict[str, np.ndarray] = {}

        try:
            _ = det.predict(rgb_by_id[touching_tiles[0].tile_id])  # warmup
            for t in tqdm(touching_tiles, desc=f"{det_name} + Layer 3A"):
                tid = t.tile_id
                rgb = rgb_by_id[tid]
                pf = pf_by_id[tid]
                raw_mask = det.predict(rgb).semantic_mask
                dec = decomposer.decompose(rgb, raw_mask, preflight_result=pf)

                off_masks[tid] = raw_mask
                on_masks[tid] = dec.refined_mask

                obs_off = detect_bulk_obstacle_mask(rgb, pf, raw_mask)
                obs_on = detect_bulk_obstacle_mask(rgb, pf, dec.refined_mask)

                off_reports.extend(
                    analyze_tile_metrology(
                        tile_id=tid,
                        rgb_u8=rgb,
                        clean_1L_components=None,
                        refined_mask_u8=raw_mask,
                        preflight_result=pf,
                        pixel_size_um=px_um,
                        spec=spec,
                        sigma_ref=sigma_ref,
                        precomputed_obstacle_mask=obs_off,
                    )
                )
                on_reports.extend(
                    analyze_tile_metrology(
                        tile_id=tid,
                        rgb_u8=rgb,
                        clean_1L_components=dec.clean_1L_components,
                        refined_mask_u8=dec.refined_mask,
                        preflight_result=pf,
                        pixel_size_um=px_um,
                        spec=spec,
                        sigma_ref=sigma_ref,
                        precomputed_obstacle_mask=obs_on,
                    )
                )
        finally:
            det.close()
            del det
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        table_c[det_name] = {
            "OFF": _evaluate_reports_purity(off_reports, off_masks, gt_by_id),
            "ON": _evaluate_reports_purity(on_reports, on_masks, gt_by_id),
        }
        if det_name == "MaskTerial":
            mt_on_reports = sorted(
                on_reports, key=lambda r: (-r.usability_score, -r.inscribed_beam.area_um2)
            )
            mt_on_masks = on_masks

    # Pick Top-6 distinct tiles for visual proof grid
    top6: list[FlakeMetrologyReport] = []
    seen_tiles: set[str] = set()
    for rep in mt_on_reports:
        if rep.tile_id not in seen_tiles:
            top6.append(rep)
            seen_tiles.add(rep.tile_id)
        if len(top6) == 6:
            break

    save_geometry_overlay_grid(top6, rgb_by_id, mt_on_masks, OUT_FIG)

    top10_serialized = [
        {
            "rank": idx + 1,
            "tile_id": r.tile_id,
            "area_px": r.area_px,
            "area_um2": round(r.area_um2, 2),
            "beam_L_x_W_um": [round(r.inscribed_beam.length_um, 2), round(r.inscribed_beam.width_um, 2)],
            "beam_area_um2": round(r.inscribed_beam.area_um2, 2),
            "corbino_diam_um": round(r.inscribed_circle.diameter_um, 2),
            "bulk_clearance_um": round(r.bulk_clearance_um, 2),
            "terrace_clearance_um": round(r.terrace_clearance_um, 2),
            "cleanliness_score": round(r.cleanliness_score, 3),
            "is_device_usable": r.is_device_usable,
            "usability_score": r.usability_score,
        }
        for idx, r in enumerate(mt_on_reports[:10])
    ]

    payload = {
        "seed": SEED,
        "pixel_size_um": px_um,
        "pixel_size_source": px_src,
        "device_spec": asdict(spec),
        "touching_1L_tile_count": len(touching_tiles),
        "stitcher_stress_test": stitch_res,
        "table_c_metrology": table_c,
        "top_10_maskterial_l2b_candidates": top10_serialized,
        "saved_figure": str(OUT_FIG.relative_to(REPO_ROOT)),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Print summary tables
    print("\n### Part A — OverlapTileStitcher 2x2 Synthetic Stress Test (15% overlap)")
    print("| Tile | Ref 1L | Raw Sub-Tile | Dedup Global | Seam Crossed | Area Err | Beam Err | Corbino Err | Status |")
    print("| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: |")
    for r in stitch_res["tiles"]:
        print(
            f"| `{r['tile_id'][:10]}` | {r['ref_1L_count']} | {r['raw_subtile_1L_count']} | "
            f"{r['dedup_global_1L_count']} | {'YES' if r['crossed_seam'] else 'NO'} | "
            f"{r['area_err_pct']:.2f}% | {r['beam_err_pct']:.2f}% | {r['corbino_err_pct']:.2f}% | "
            f"{'PASS' if r['passed'] else 'FAIL'} |"
        )

    print(f"\n### Part B — Table C Inscribed Device Metrology (`Real_GrapheneH/test`, {len(touching_tiles)} Touching-1L tiles, nominal {px_um:.2f} um/px)")
    print("| Detector | L2B | Total `1L` | Usable `1L` | Pure% | Mean Beam (um^2) | Total Usable Beam (um^2) | Mean Corb D (um) | Mean Bulk Clr (um) | Usability |")
    print("| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for det_name in ("MaskTerial", "Unet-GPU-AMP"):
        for mode in ("OFF", "ON"):
            m = table_c[det_name][mode]
            print(
                f"| `{det_name}` | {mode} | {m['total_1L_flakes']} | {m['device_usable_1L_count']} | "
                f"{m['usable_gt_purity_pct']:.1f}% | {m['mean_usable_beam_area_um2']:.2f} | "
                f"{m['total_usable_beam_area_um2']:.1f} | {m['mean_corbino_diameter_um']:.2f} | "
                f"{m['mean_bulk_clearance_um']:.2f} | {m['mean_usability_score']:.1f} |"
            )

    print("\n### Top-10 Ranked Real `1L` Candidates (`MaskTerial + Layer 2B`)")
    print("| Rank | Tile | Area (um^2) | Beam L×W (um) | Beam Area | Corb D (um) | Bulk Clr | Clean | Usability | Spec |")
    print("| ---: | :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |")
    for c in top10_serialized:
        lxw = f"{c['beam_L_x_W_um'][0]:.1f}x{c['beam_L_x_W_um'][1]:.1f}"
        print(
            f"| {c['rank']} | `{c['tile_id'][:10]}` | {c['area_um2']:.1f} | {lxw} | "
            f"{c['beam_area_um2']:.1f} | {c['corbino_diam_um']:.1f} | {c['bulk_clearance_um']:.1f} | "
            f"{c['cleanliness_score']:.3f} | {c['usability_score']:.1f} | "
            f"{'PASS' if c['is_device_usable'] else 'FAIL'} |"
        )

    print(f"\nSaved JSON   : {OUT_JSON}")
    print(f"Saved Figure : {OUT_FIG}")


if __name__ == "__main__":
    main()
