"""Day 8 (Layer 4): Statistical yield analytics, active Raman/AFM queue & FIG-08."""

from __future__ import annotations

import gc
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.adapters import ScanTile, ZenodoMaskTerialAdapter
from src.analytics import (
    ActiveVerificationQueue,
    VerificationCandidate,
    YieldAnalyzer,
)
from src.detectors import MaskTerialDetector, UnetFlakeDetector
from src.metrology import (
    NOMINAL_PIXEL_SIZE_UM,
    DeviceSpec,
    analyze_tile_metrology,
    detect_bulk_obstacle_mask,
    extract_constellation,
)
from src.preflight import OpticalPreflightGate
from src.terrace import SubFlakeTerraceDecomposer

EVAL_MANIFESTS_PATH = REPO_ROOT / "results" / "benchmarks" / "eval_manifests.json"
TERRACE_PROFILE_PATH = REPO_ROOT / "weights" / "terrace" / "terrace_profile_graphene_h.json"
UNET_CKPT_PATH = REPO_ROOT / "weights" / "unet" / "best.pth"
OUT_DIR = REPO_ROOT / "results" / "analytics"
PIXEL_SIZE_SOURCE = "nominal_0.25um_px"
MIN_AREA_PX = 50


def _set_seeds(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_manifest_tiles(
    adapter: ZenodoMaskTerialAdapter,
    manifest_entry: dict[str, Any],
) -> list[ScanTile]:
    scan = adapter.load_scan(manifest_entry["split"], subset=manifest_entry["subset"])
    by_id = {t.tile_id: t for t in scan.tiles}
    tile_ids = list(manifest_entry["tile_ids"])
    missing = [tid for tid in tile_ids if tid not in by_id]
    if missing:
        raise KeyError(f"Missing {len(missing)} tiles from {manifest_entry['split']}/{manifest_entry['subset']}: {missing[:5]}")
    return [by_id[tid] for tid in tile_ids]


def _has_large_1l(mask_u8: np.ndarray, min_area_px: int = MIN_AREA_PX) -> bool:
    mono = (mask_u8 == 1).astype(np.uint8)
    if int(np.count_nonzero(mono)) < min_area_px:
        return False
    n_lbl, _lbls, stats, _ = cv2.connectedComponentsWithStats(mono, connectivity=8)
    for lbl in range(1, n_lbl):
        if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_area_px:
            return True
    return False


def _analyze_gt_batch(
    batch_name: str,
    adapter: ZenodoMaskTerialAdapter,
    tiles: list[ScanTile],
    spec: DeviceSpec,
    max_workers: int = 8,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Run GT-mask Layer 3A + 3B geometry on a leakage-free batch (min_area_px=50)."""

    def _process_one(tile: ScanTile) -> tuple[str, list[dict[str, Any]], int]:
        gt_mask = adapter.load_tile_mask(tile)
        if gt_mask is None or not _has_large_1l(gt_mask, MIN_AREA_PX):
            return tile.tile_id, [], 0
        rgb = adapter.load_tile_image(tile)
        gate = OpticalPreflightGate()
        pf = gate.run(rgb)
        bulk_mask = detect_bulk_obstacle_mask(rgb, pf, gt_mask, min_obstacle_area_px=MIN_AREA_PX)
        reports = analyze_tile_metrology(
            tile_id=tile.tile_id,
            rgb_u8=rgb,
            clean_1L_components=None,
            refined_mask_u8=gt_mask,
            preflight_result=pf,
            pixel_size_um=NOMINAL_PIXEL_SIZE_UM,
            spec=spec,
            min_area_px=MIN_AREA_PX,
            precomputed_obstacle_mask=bulk_mask,
        )
        recs: list[dict[str, Any]] = []
        usable_cnt = 0
        for rep in reports:
            const = extract_constellation(
                rep, bulk_mask, pixel_size_um=NOMINAL_PIXEL_SIZE_UM
            )
            k_lm = len(const.landmarks)
            if rep.is_device_usable:
                usable_cnt += 1
            recs.append(
                {
                    "batch_name": batch_name,
                    "tile_id": rep.tile_id,
                    "flake_id": int(rep.flake_id),
                    "area_px": int(rep.area_px),
                    "area_um2": float(rep.area_um2),
                    "beam_length_um": float(rep.inscribed_beam.length_um),
                    "beam_width_um": float(rep.inscribed_beam.width_um),
                    "beam_area_um2": float(rep.inscribed_beam.area_um2),
                    "corbino_diameter_um": float(rep.inscribed_circle.diameter_um),
                    "cleanliness_score": float(rep.cleanliness_score),
                    "bulk_clearance_um": float(rep.bulk_clearance_um),
                    "terrace_clearance_um": float(rep.terrace_clearance_um),
                    "is_touching_terrace": bool(rep.terrace_clearance_um <= 1.25),
                    "k_landmarks": int(k_lm),
                    "relocalization_ready": bool(k_lm >= 3),
                    "is_device_usable": bool(rep.is_device_usable),
                    "usability_score": float(rep.usability_score),
                    "pixel_size_source": PIXEL_SIZE_SOURCE,
                }
            )
        return tile.tile_id, recs, usable_cnt

    all_records: list[dict[str, Any]] = []
    tile_usable_counts = np.zeros(len(tiles), dtype=np.float64)
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        results = list(
            tqdm(
                ex.map(_process_one, tiles),
                total=len(tiles),
                desc=f"Part A GT yield [{batch_name}]",
            )
        )
    for idx, (_tid, recs, u_cnt) in enumerate(results):
        all_records.extend(recs)
        tile_usable_counts[idx] = float(u_cnt)
    return all_records, tile_usable_counts


def _run_synthetic_recipe_demo(analyzer: YieldAnalyzer) -> dict[str, Any]:
    """Clearly separated synthetic unit test verifying YieldAnalyzer statistical recovery."""
    rng = np.random.default_rng(42)
    recipes = [
        {"name": "R1_80C_20mms", "bake_temp_C": 80.0, "peel_speed_mm_s": 20.0, "true_lambda": 0.25},
        {"name": "R2_100C_12mms", "bake_temp_C": 100.0, "peel_speed_mm_s": 12.0, "true_lambda": 0.42},
        {"name": "R3_120C_6mms", "bake_temp_C": 120.0, "peel_speed_mm_s": 6.0, "true_lambda": 0.68},
        {"name": "R4_140C_3mms", "bake_temp_C": 140.0, "peel_speed_mm_s": 3.0, "true_lambda": 1.05},
    ]
    n_tiles = 80
    batch_counts: dict[str, np.ndarray] = {}
    summaries: list[dict[str, Any]] = []
    tile_temps: list[float] = []
    tile_speeds: list[float] = []
    tile_yields: list[float] = []

    for rec in recipes:
        counts = rng.poisson(rec["true_lambda"], size=n_tiles).astype(np.float64)
        batch_counts[rec["name"]] = counts
        tile_temps.extend([rec["bake_temp_C"]] * n_tiles)
        tile_speeds.extend([rec["peel_speed_mm_s"]] * n_tiles)
        tile_yields.extend(counts.tolist())

        # Build lightweight synthetic flake records matching counts
        syn_records: list[dict[str, Any]] = []
        for t_idx, c_val in enumerate(counts):
            for f_idx in range(int(c_val)):
                syn_records.append(
                    {
                        "tile_id": f"{rec['name']}_{t_idx:03d}",
                        "flake_id": f_idx + 1,
                        "area_um2": float(rng.uniform(18.0, 65.0)),
                        "beam_area_um2": float(rng.uniform(7.0, 28.0)),
                        "terrace_clearance_um": float(rng.uniform(0.5, 10.0)),
                        "k_landmarks": int(rng.choice([2, 3, 3, 3])),
                        "is_device_usable": True,
                    }
                )
        s = analyzer.summarize_batch(
            rec["name"], n_tiles=n_tiles, flake_records=syn_records, tile_usable_counts=counts
        )
        d = asdict(s)
        d["bake_temp_C"] = rec["bake_temp_C"]
        d["peel_speed_mm_s"] = rec["peel_speed_mm_s"]
        d["true_lambda_per_tile"] = rec["true_lambda"]
        summaries.append(d)

    kw = analyzer.compare_batches_kruskal(batch_counts)
    mw_best_vs_worst = analyzer.compare_pair_mannwhitney(
        "R4_140C_3mms", batch_counts["R4_140C_3mms"],
        "R1_80C_20mms", batch_counts["R1_80C_20mms"],
    )
    sp_temp = analyzer.spearman_process_correlation(tile_temps, tile_yields)
    sp_speed = analyzer.spearman_process_correlation(tile_speeds, tile_yields)

    passed = bool(
        kw.best_batch == "R4_140C_3mms"
        and kw.p_value < 0.01
        and sp_temp["rho"] > 0.2
        and sp_speed["rho"] < -0.2
    )
    return {
        "is_synthetic_demo": True,
        "description": "Simulated 4-recipe OtaNano exfoliation sweep unit test (strictly separate from real Zenodo 15765514 metrics).",
        "n_tiles_per_recipe": n_tiles,
        "recipes": summaries,
        "kruskal_wallis": asdict(kw),
        "mannwhitney_best_vs_worst": asdict(mw_best_vs_worst),
        "spearman_bake_temp_C": sp_temp,
        "spearman_peel_speed_mm_s": sp_speed,
        "unit_test_passed": passed,
    }


def _match_comp_contrast(
    rep_centroid_xy: tuple[float, float],
    rep_area_px: int,
    clean_comps: list[Any],
    cmap: np.ndarray,
    comp_bool: np.ndarray,
) -> tuple[float, float, float]:
    """Reuse matched Layer 2B component mean signed contrast RGB, else compute directly."""
    cx, cy = rep_centroid_xy
    for c in clean_comps:
        if abs(c.centroid_xy[0] - cx) <= 2.5 and abs(c.centroid_xy[1] - cy) <= 2.5 and c.area_px == rep_area_px:
            return tuple(float(v) for v in c.mean_contrast_rgb)  # type: ignore[return-value]
    pts = cmap[comp_bool].astype(np.float64)
    if pts.shape[0] == 0:
        return (0.0, 0.0, 0.0)
    return tuple(float(v) for v in np.mean(pts, axis=0).tolist())  # type: ignore[return-value]


def _run_active_queue_benchmark(
    adapter: ZenodoMaskTerialAdapter,
    tiles_h100: list[ScanTile],
    spec: DeviceSpec,
    queue: ActiveVerificationQueue,
) -> tuple[list[VerificationCandidate], dict[str, Any]]:
    """Run strictly sequential MaskTerial -> L2B -> L3A/B, then Unet-GPU-AMP -> L2B on H_onnx100."""
    gate = OpticalPreflightGate()
    decomposer = SubFlakeTerraceDecomposer.from_profile_path(
        TERRACE_PROFILE_PATH, preflight_gate=gate
    )

    # Compact per-candidate records storing only padded binary ROI mask (low RAM)
    raw_cands: list[dict[str, Any]] = []
    roi_pad = 8
    tiles_with_cands: set[str] = set()

    print("\n[Part B1] Running MaskTerial + Layer 2B + Layer 3A/3B on H_onnx100 (100 tiles)...")
    t0_mt = time.perf_counter()
    mt_det = MaskTerialDetector(device="cuda")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    # Warmup on first tile
    _ = mt_det.predict(adapter.load_tile_image(tiles_h100[0]))

    for tile in tqdm(tiles_h100, desc="B1 MaskTerial+L2B+L3"):
        rgb = adapter.load_tile_image(tile)
        gt_mask = adapter.load_tile_mask(tile)
        assert gt_mask is not None
        h, w = gt_mask.shape

        pf = gate.run(rgb)
        mt_res = mt_det.predict(rgb)
        decomp = decomposer.decompose(rgb, mt_res.semantic_mask, preflight_result=pf)
        refined = decomp.refined_mask

        mono_bin = (refined == 1).astype(np.uint8)
        if not _has_large_1l(refined, MIN_AREA_PX):
            continue

        bulk_mask = detect_bulk_obstacle_mask(rgb, pf, refined, min_obstacle_area_px=MIN_AREA_PX)
        reports = analyze_tile_metrology(
            tile_id=tile.tile_id,
            rgb_u8=rgb,
            clean_1L_components=decomp.clean_1L_components,
            refined_mask_u8=refined,
            preflight_result=pf,
            pixel_size_um=NOMINAL_PIXEL_SIZE_UM,
            spec=spec,
            min_area_px=MIN_AREA_PX,
            precomputed_obstacle_mask=bulk_mask,
        )
        if not reports:
            continue

        n_lbl, labels, _stats, _cents = cv2.connectedComponentsWithStats(mono_bin, connectivity=8)
        for rep in reports:
            cx_i = int(round(np.clip(rep.centroid_xy[0], 0, w - 1)))
            cy_i = int(round(np.clip(rep.centroid_xy[1], 0, h - 1)))
            lbl = int(labels[cy_i, cx_i])
            if lbl == 0:
                # Centroid may fall in a concavity; find most overlapping label inside bbox
                bx0, by0, bx1, by1 = rep.bbox_xyxy
                patch = labels[by0:by1, bx0:bx1]
                nz = patch[patch > 0]
                if nz.size == 0:
                    continue
                vals, cnts = np.unique(nz, return_counts=True)
                lbl = int(vals[int(np.argmax(cnts))])
            comp_bool = labels == lbl
            comp_area = int(np.count_nonzero(comp_bool))
            if comp_area < MIN_AREA_PX:
                continue

            # GT oracle purity & terrace bleed ratio on this predicted 1L component
            gt_vals = gt_mask[comp_bool]
            gt_1l_purity = float(np.sum(gt_vals == 1) / comp_area)
            gt_bleed_ratio = float(np.sum(gt_vals >= 2) / comp_area)

            # Layer 3B constellation (strict K>=3 rule enforced for relocalization_ready)
            const = extract_constellation(rep, bulk_mask, pixel_size_um=NOMINAL_PIXEL_SIZE_UM)
            k_lm = len(const.landmarks)

            # Contrast Mahalanobis distance to calibrated 1L profile
            mean_c_rgb = _match_comp_contrast(
                rep.centroid_xy, rep.area_px, decomp.clean_1L_components, pf.contrast_map, comp_bool
            )
            mh_dist = queue.compute_mahalanobis_1L(mean_c_rgb)

            # Store compact padded ROI mask for cross-detector disagreement
            bx0, by0, bx1, by1 = rep.bbox_xyxy
            rx0 = max(0, bx0 - roi_pad)
            ry0 = max(0, by0 - roi_pad)
            rx1 = min(w, bx1 + roi_pad)
            ry1 = min(h, by1 + roi_pad)
            mt_roi_u8 = comp_bool[ry0:ry1, rx0:rx1].astype(np.uint8)

            tiles_with_cands.add(tile.tile_id)
            raw_cands.append(
                {
                    "tile_id": rep.tile_id,
                    "flake_id": int(rep.flake_id),
                    "usability_score": float(rep.usability_score),
                    "cleanliness_score": float(rep.cleanliness_score),
                    "beam_area_um2": float(rep.inscribed_beam.area_um2),
                    "corbino_diameter_um": float(rep.inscribed_circle.diameter_um),
                    "is_device_usable": bool(rep.is_device_usable),
                    "k_landmarks": int(k_lm),
                    "relocalization_ready": bool(k_lm >= 3),
                    "mahalanobis_1L_dist": float(mh_dist),
                    "gt_1L_purity": gt_1l_purity,
                    "gt_bleed_ratio": gt_bleed_ratio,
                    "roi_xyxy": (rx0, ry0, rx1, ry1),
                    "mt_roi_u8": mt_roi_u8,
                }
            )

    mt_peak_vram_mb = (
        float(torch.cuda.max_memory_allocated() / (1024 ** 2))
        if torch.cuda.is_available()
        else 0.0
    )
    mt_wall_s = float(time.perf_counter() - t0_mt)
    mt_det.close()
    del mt_det
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        f"[Part B1] Done in {mt_wall_s:.1f}s | Candidates={len(raw_cands)} across "
        f"{len(tiles_with_cands)} tiles | Peak VRAM={mt_peak_vram_mb:.1f} MB"
    )

    # Index candidates by tile_id for single-pass Unet inference
    cands_by_tile: dict[str, list[int]] = {}
    for idx, rc in enumerate(raw_cands):
        cands_by_tile.setdefault(rc["tile_id"], []).append(idx)

    print(f"\n[Part B2] Running Unet-GPU-AMP + Layer 2B on {len(tiles_with_cands)} candidate tiles...")
    t0_un = time.perf_counter()
    unet_det = UnetFlakeDetector(checkpoint_path=UNET_CKPT_PATH, device="cuda", use_amp=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    _ = unet_det.predict(adapter.load_tile_image(tiles_h100[0]))

    disagreements = np.zeros(len(raw_cands), dtype=np.float64)
    tile_lookup = {t.tile_id: t for t in tiles_h100}
    for tid in tqdm(sorted(tiles_with_cands), desc="B2 Unet-GPU-AMP+L2B"):
        tile = tile_lookup[tid]
        rgb = adapter.load_tile_image(tile)
        pf = gate.run(rgb)
        un_res = unet_det.predict(rgb)
        un_decomp = decomposer.decompose(rgb, un_res.semantic_mask, preflight_result=pf)
        un_mono = (un_decomp.refined_mask == 1).astype(np.uint8)

        for idx in cands_by_tile[tid]:
            rx0, ry0, rx1, ry1 = raw_cands[idx]["roi_xyxy"]
            mt_roi = raw_cands[idx]["mt_roi_u8"] > 0
            un_roi = un_mono[ry0:ry1, rx0:rx1] > 0
            inter = int(np.count_nonzero(mt_roi & un_roi))
            union = int(np.count_nonzero(mt_roi | un_roi))
            iou = (inter / union) if union > 0 else 0.0
            disagreements[idx] = float(np.clip(1.0 - iou, 0.0, 1.0))

    unet_peak_vram_mb = (
        float(torch.cuda.max_memory_allocated() / (1024 ** 2))
        if torch.cuda.is_available()
        else 0.0
    )
    unet_wall_s = float(time.perf_counter() - t0_un)
    unet_det.close()
    del unet_det
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        f"[Part B2] Done in {unet_wall_s:.1f}s | Peak VRAM={unet_peak_vram_mb:.1f} MB"
    )

    candidates: list[VerificationCandidate] = []
    for idx, rc in enumerate(raw_cands):
        dis = float(disagreements[idx])
        mh = float(rc["mahalanobis_1L_dist"])
        unc = queue.compute_uncertainty(mh, dis)
        candidates.append(
            VerificationCandidate(
                tile_id=rc["tile_id"],
                flake_id=rc["flake_id"],
                usability_score=rc["usability_score"],
                cleanliness_score=rc["cleanliness_score"],
                beam_area_um2=rc["beam_area_um2"],
                corbino_diameter_um=rc["corbino_diameter_um"],
                is_device_usable=rc["is_device_usable"],
                k_landmarks=rc["k_landmarks"],
                relocalization_ready=rc["relocalization_ready"],
                mahalanobis_1L_dist=mh,
                detector_disagreement=dis,
                uncertainty_score=unc,
                gt_1L_purity=rc["gt_1L_purity"],
                gt_bleed_ratio=rc["gt_bleed_ratio"],
            )
        )

    runtime_info = {
        "n_tiles_scanned": len(tiles_h100),
        "n_tiles_with_candidates": len(tiles_with_cands),
        "n_candidates": len(candidates),
        "maskterial_wall_s": mt_wall_s,
        "maskterial_peak_vram_mb": mt_peak_vram_mb,
        "unet_wall_s": unet_wall_s,
        "unet_peak_vram_mb": unet_peak_vram_mb,
        "disagreement_mean": float(np.mean(disagreements)) if len(disagreements) else 0.0,
        "disagreement_median": float(np.median(disagreements)) if len(disagreements) else 0.0,
        "mahalanobis_mean": float(np.mean([c.mahalanobis_1L_dist for c in candidates])) if candidates else 0.0,
        "mahalanobis_median": float(np.median([c.mahalanobis_1L_dist for c in candidates])) if candidates else 0.0,
    }
    return candidates, runtime_info


def _render_fig08(
    real_summaries: list[dict[str, Any]],
    kw_real: dict[str, Any],
    policy_eval: dict[str, Any],
    output_path: Path,
) -> Path:
    """Render publication-grade 3-panel FIG-08 (150 DPI) with zero overlapping text."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.6), dpi=150, facecolor="white")
    fig.subplots_adjust(left=0.048, right=0.985, top=0.80, bottom=0.16, wspace=0.25)

    # --- Panel 1: Real Cross-Setup Exfoliation Yield ---
    ax0 = axes[0]
    short_labels = ["GrapheneH\n(n=480)", "GrapheneM dedup\n(n=71)", "GrapheneL dedup\n(n=300)"]
    x = np.arange(len(real_summaries))
    bw = 0.36
    total_y = [s["yield_1L_per_100_tiles"] for s in real_summaries]
    usable_y = [s["usable_1L_per_100_tiles"] for s in real_summaries]
    err_lo = [max(0.0, s["usable_1L_per_100_tiles"] - s["usable_ci95_low"]) for s in real_summaries]
    err_hi = [max(0.0, s["usable_ci95_high"] - s["usable_1L_per_100_tiles"]) for s in real_summaries]

    bars_tot = ax0.bar(x - bw / 2, total_y, width=bw, color="#5C85D6", edgecolor="#1E3A5F", linewidth=0.9, label="Total 1L (>=50 px)")
    bars_use = ax0.bar(
        x + bw / 2, usable_y, width=bw, color="#2E9E6B", edgecolor="#144D33", linewidth=0.9,
        yerr=[err_lo, err_hi], capsize=4.5, error_kw={"elinewidth": 1.4, "ecolor": "#144D33"},
        label="Device-Usable 1L (95% CI)",
    )

    y_max = max(max(total_y, default=1.0), max((u + eh for u, eh in zip(usable_y, err_hi)), default=1.0))
    ax0.set_ylim(0, y_max * 1.56)
    for b_t, b_u, s, eh in zip(bars_tot, bars_use, real_summaries, err_hi):
        ax0.text(b_t.get_x() + b_t.get_width() / 2, b_t.get_height() + y_max * 0.02, f"{b_t.get_height():.1f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#1E3A5F")
        ax0.text(b_u.get_x() + b_u.get_width() / 2, b_u.get_height() + eh + y_max * 0.02, f"{b_u.get_height():.1f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#144D33")
        pill_y = max(b_t.get_height(), b_u.get_height() + eh) + y_max * 0.14
        ax0.text(
            b_t.get_x() + bw, pill_y,
            f"med={s['median_area_um2']:.1f} um²",
            ha="center", va="center", fontsize=7.5, color="#37474F",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#ECEFF1", edgecolor="#CFD8DC", lw=0.7),
        )

    p_str = f"{kw_real['p_value']:.3f}" if kw_real["p_value"] >= 0.001 else f"{kw_real['p_value']:.1e}"
    ax0.text(
        0.025, 0.97,
        f"Kruskal-Wallis: H={kw_real['statistic']:.2f}, p={p_str}\nScale: 0.25 um/px (nominal)",
        transform=ax0.transAxes, ha="left", va="top", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF8E1", edgecolor="#FFD54F", lw=0.8),
    )
    ax0.set_xticks(x)
    ax0.set_xticklabels(short_labels, fontsize=8.8)
    ax0.set_ylabel("Flakes per 100 Tiles", fontsize=10, fontweight="bold")
    ax0.set_title("A. Real Cross-Setup Monolayer Yield (GT)", fontsize=10.8, fontweight="bold", pad=10)
    ax0.grid(axis="y", linestyle="--", alpha=0.45)
    ax0.set_axisbelow(True)
    ax0.legend(loc="upper right", bbox_to_anchor=(0.99, 0.985), fontsize=7.5, framealpha=0.94)

    # --- Panel 2: Confirmed Usable 1L Devices Found ---
    pols = policy_eval["policies"]
    budgets = [r["budget"] for r in pols["random"]]
    rand_u = np.array([r["confirmed_usable_mean"] for r in pols["random"]])
    rand_u_std = np.array([r["confirmed_usable_std"] for r in pols["random"]])
    exp_u = np.array([r["confirmed_usable"] for r in pols["exploitation"]])
    hyb_u = np.array([r["confirmed_usable"] for r in pols["hybrid_active"]])

    ax1 = axes[1]
    ax1.plot(budgets, rand_u, color="#78909C", lw=2.0, ls="--", marker="o", ms=5.5, label="Random (50-seed mean ± 1σ)")
    ax1.fill_between(budgets, np.maximum(0, rand_u - rand_u_std), rand_u + rand_u_std, color="#78909C", alpha=0.18)
    ax1.plot(budgets, exp_u, color="#1565C0", lw=2.3, marker="s", ms=6.0, label="Exploitation (Usability)")
    ax1.plot(budgets, hyb_u, color="#2E7D32", lw=2.5, marker="^", ms=6.8, label="Hybrid Active (60/40)")

    ax1.set_xticks(budgets)
    ax1.set_xlabel("Raman/AFM Scan Budget (B flakes)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Confirmed Usable 1L Devices Found", fontsize=10, fontweight="bold")
    ax1.set_title("B. Device Discovery Efficiency (H_onnx100)", fontsize=10.8, fontweight="bold", pad=10)
    u_top = max(float(np.max(exp_u)), float(np.max(hyb_u)), float(np.max(rand_u + rand_u_std)), 1.0)
    ax1.set_ylim(0, u_top * 1.24)
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="upper left", fontsize=8.0, framealpha=0.92)
    ax1.text(
        0.97, 0.05,
        f"Pool: {policy_eval['total_confirmed_usable_in_pool']}/{policy_eval['n_candidates']} confirmed usable",
        transform=ax1.transAxes, ha="right", va="bottom", fontsize=7.6, color="#37474F",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F5F5F5", edgecolor="#CFD8DC", lw=0.7),
    )

    # --- Panel 3: True Model Errors Caught ---
    rand_e = np.array([r["errors_caught_mean"] for r in pols["random"]])
    rand_e_std = np.array([r["errors_caught_std"] for r in pols["random"]])
    exp_e = np.array([r["errors_caught"] for r in pols["exploitation"]])
    hyb_e = np.array([r["errors_caught"] for r in pols["hybrid_active"]])

    ax2 = axes[2]
    ax2.plot(budgets, rand_e, color="#78909C", lw=2.0, ls="--", marker="o", ms=5.5, label="Random (50-seed mean ± 1σ)")
    ax2.fill_between(budgets, np.maximum(0, rand_e - rand_e_std), rand_e + rand_e_std, color="#78909C", alpha=0.18)
    ax2.plot(budgets, exp_e, color="#1565C0", lw=2.3, marker="s", ms=6.0, label="Exploitation (Usability)")
    ax2.plot(budgets, hyb_e, color="#D84315", lw=2.5, marker="D", ms=5.8, label="Hybrid Active (60/40)")

    ax2.set_xticks(budgets)
    ax2.set_xlabel("Raman/AFM Scan Budget (B flakes)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Model Errors Caught (FP / Bleed≥15%)", fontsize=10, fontweight="bold")
    ax2.set_title("C. Active Error Discovery (H_onnx100)", fontsize=10.8, fontweight="bold", pad=10)
    e_top = max(float(np.max(exp_e)), float(np.max(hyb_e)), float(np.max(rand_e + rand_e_std)), 1.0)
    ax2.set_ylim(0, e_top * 1.24)
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=8.0, framealpha=0.92)
    ax2.text(
        0.97, 0.05,
        f"Pool: {policy_eval['total_model_errors_in_pool']}/{policy_eval['n_candidates']} model errors",
        transform=ax2.transAxes, ha="right", va="bottom", fontsize=7.6, color="#37474F",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F5F5F5", edgecolor="#CFD8DC", lw=0.7),
    )

    fig.suptitle(
        "Layer 4: Cross-Setup Monolayer Yield Analytics & Active Raman/AFM Verification Queue (FIG-08)",
        fontsize=13.5, fontweight="bold", y=0.94,
    )
    fig.text(
        0.5, 0.025,
        "Zero cross-split leakage (eval_manifests.json) | min_area_px=50 speck filter | K≥3 bulk landmarks for relocalization | Oracle: GT 1L purity ≥ 50% & bleed ≥ 15%",
        ha="center", va="center", fontsize=8.2, color="#455A64",
    )
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def main() -> None:
    _set_seeds(42)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    manifests_json = json.loads(EVAL_MANIFESTS_PATH.read_text(encoding="utf-8"))
    manifests = manifests_json["manifests"]

    adapter = ZenodoMaskTerialAdapter()
    spec = DeviceSpec()
    analyzer = YieldAnalyzer(n_bootstrap=1000, seed=42, touching_dist_um=1.25, pixel_size_source=PIXEL_SIZE_SOURCE)
    queue = ActiveVerificationQueue(profile_path=TERRACE_PROFILE_PATH, mh_norm_ref=5.0, exploit_fraction=0.60, pixel_size_source=PIXEL_SIZE_SOURCE)

    # --- PART A: Real Cross-Setup Yield Analytics ---
    print("=== PART A: Real Cross-Setup Yield Analytics (Leakage-Free GT) ===")
    real_keys = [
        ("Real_GrapheneH", "Real_GrapheneH_test_all"),
        ("Real_GrapheneM_dedup", "Real_GrapheneM_test_dedup"),
        ("Real_GrapheneL_dedup300", "Real_GrapheneL_test_dedup300"),
    ]
    real_summaries: list[dict[str, Any]] = []
    batch_tile_counts: dict[str, np.ndarray] = {}
    all_gt_records: list[dict[str, Any]] = []

    for label, mkey in real_keys:
        entry = manifests[mkey]
        tiles = _load_manifest_tiles(adapter, entry)
        recs, counts = _analyze_gt_batch(label, adapter, tiles, spec, max_workers=8)
        summary = analyzer.summarize_batch(
            label, n_tiles=len(tiles), flake_records=recs, tile_usable_counts=counts
        )
        real_summaries.append(asdict(summary))
        batch_tile_counts[label] = counts
        all_gt_records.extend(recs)

    kw_real = analyzer.compare_batches_kruskal(batch_tile_counts)
    pairwise_real = {
        "H_vs_M": asdict(analyzer.compare_pair_mannwhitney(
            "Real_GrapheneH", batch_tile_counts["Real_GrapheneH"],
            "Real_GrapheneM_dedup", batch_tile_counts["Real_GrapheneM_dedup"],
        )),
        "H_vs_L": asdict(analyzer.compare_pair_mannwhitney(
            "Real_GrapheneH", batch_tile_counts["Real_GrapheneH"],
            "Real_GrapheneL_dedup300", batch_tile_counts["Real_GrapheneL_dedup300"],
        )),
        "M_vs_L": asdict(analyzer.compare_pair_mannwhitney(
            "Real_GrapheneM_dedup", batch_tile_counts["Real_GrapheneM_dedup"],
            "Real_GrapheneL_dedup300", batch_tile_counts["Real_GrapheneL_dedup300"],
        )),
    }

    # Clearly separated synthetic recipe optimization demo
    synthetic_demo = _run_synthetic_recipe_demo(analyzer)

    # --- PART B: Real Active Raman/AFM Queue Benchmark (H_onnx100) ---
    print("\n=== PART B: Real Active Raman/AFM Queue Benchmark (H_onnx100) ===")
    tiles_h100 = _load_manifest_tiles(adapter, manifests["Real_GrapheneH_test_onnx100"])
    candidates, queue_runtime = _run_active_queue_benchmark(adapter, tiles_h100, spec, queue)

    # Export full candidate catalog & Top-15 Hybrid Active Queue
    catalog_csv = OUT_DIR / "flake_catalog_h100.csv"
    queue_csv = OUT_DIR / "raman_verification_queue.csv"
    queue.export_queue_csv(candidates, catalog_csv)
    top15_hybrid = queue.select(candidates, budget=15, policy="hybrid_active")
    queue.export_queue_csv(top15_hybrid, queue_csv)

    policy_eval = queue.evaluate_policies(
        candidates,
        budgets=(5, 10, 15, 20, 25),
        n_random_trials=50,
        seed=42,
        minutes_per_flake=8.0,
    )

    # Render FIG-08
    fig_path = OUT_DIR / "yield_and_active_queue.png"
    _render_fig08(real_summaries, asdict(kw_real), policy_eval, fig_path)

    # Save structured metrics JSON
    total_wall_s = float(time.perf_counter() - t_start)
    metrics_payload = {
        "pixel_size_um": NOMINAL_PIXEL_SIZE_UM,
        "pixel_size_source": PIXEL_SIZE_SOURCE,
        "min_area_px": MIN_AREA_PX,
        "relocalization_min_landmarks": 3,
        "device_spec": asdict(spec),
        "real_cross_setup_yield": {
            "manifest_source": str(EVAL_MANIFESTS_PATH),
            "batches": real_summaries,
            "kruskal_wallis": asdict(kw_real),
            "pairwise_mannwhitney": pairwise_real,
            "total_gt_1L_records": len(all_gt_records),
        },
        "active_verification_queue": {
            "manifest_key": "Real_GrapheneH_test_onnx100",
            "runtime": queue_runtime,
            "policy_evaluation": policy_eval,
            "top15_hybrid_queue": [asdict(c) for c in top15_hybrid],
            "catalog_csv": str(catalog_csv),
            "queue_csv": str(queue_csv),
        },
        "synthetic_recipe_demo": synthetic_demo,
        "figure_path": str(fig_path),
        "total_wall_s": total_wall_s,
    }
    metrics_path = OUT_DIR / "layer4_metrics.json"
    YieldAnalyzer.export_json(metrics_payload, metrics_path)

    # --- Print Concise Summary Tables ---
    print("\n--- Table 1: Real Cross-Setup Exfoliation Yield (Leakage-Free GT, min_area_px=50) ---")
    print("| Batch | Tiles | Total 1L | Usable 1L | 1L/100 | Usable/100 (95% CI) | Med Area (um^2) | Mean Beam (um^2) | Touching% | K>=3% |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in real_summaries:
        print(
            f"| {s['batch_name']} | {s['n_tiles']} | {s['total_1L_flakes']} | {s['usable_1L_flakes']} | "
            f"{s['yield_1L_per_100_tiles']:.1f} | "
            f"{s['usable_1L_per_100_tiles']:.1f} [{s['usable_ci95_low']:.1f}, {s['usable_ci95_high']:.1f}] | "
            f"{s['median_area_um2']:.2f} | {s['mean_beam_area_um2']:.2f} | "
            f"{s['touching_terrace_rate']*100:.1f}% | {s['k3_reloc_ready_rate']*100:.1f}% |"
        )
    print(f"Kruskal-Wallis: H={kw_real.statistic:.3f}, p={kw_real.p_value:.4g}, best={kw_real.best_batch}, uplift={kw_real.uplift_pct:.1f}%")
    for pk, pv in pairwise_real.items():
        print(f"  {pk}: U={pv['statistic']:.1f}, p={pv['p_value']:.4g}, Cliff's delta={pv['effect_size_cliffs_delta']:+.3f}")

    print(f"\n--- Synthetic Recipe Demo (SEPARATE UNIT TEST): passed={synthetic_demo['unit_test_passed']} ---")
    print(
        f"  KW: H={synthetic_demo['kruskal_wallis']['statistic']:.2f}, p={synthetic_demo['kruskal_wallis']['p_value']:.3e}, "
        f"best={synthetic_demo['kruskal_wallis']['best_batch']} | "
        f"Spearman temp rho={synthetic_demo['spearman_bake_temp_C']['rho']:+.3f} (p={synthetic_demo['spearman_bake_temp_C']['p_value']:.2e}), "
        f"speed rho={synthetic_demo['spearman_peel_speed_mm_s']['rho']:+.3f} (p={synthetic_demo['spearman_peel_speed_mm_s']['p_value']:.2e})"
    )

    print(f"\n--- Table 2: Active Raman/AFM Queue Benchmark (H_onnx100, n={policy_eval['n_candidates']} candidates) ---")
    print(
        f"Pool: {policy_eval['total_confirmed_usable_in_pool']} confirmed usable "
        f"({policy_eval['pool_usable_rate']*100:.1f}%), "
        f"{policy_eval['total_model_errors_in_pool']} model errors "
        f"({policy_eval['pool_error_rate']*100:.1f}%)"
    )
    print("| Budget B | Random Usable | Exploit Usable | Hybrid Usable (Prec@B) | Random Err | Exploit Err | Hybrid Err | Hybrid Time Saved (min) |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r_row, e_row, h_row in zip(
        policy_eval["policies"]["random"],
        policy_eval["policies"]["exploitation"],
        policy_eval["policies"]["hybrid_active"],
    ):
        print(
            f"| {r_row['budget']} | "
            f"{r_row['confirmed_usable_mean']:.2f}±{r_row['confirmed_usable_std']:.2f} | "
            f"{e_row['confirmed_usable']} | "
            f"{h_row['confirmed_usable']} ({h_row['precision_at_b']*100:.1f}%) | "
            f"{r_row['errors_caught_mean']:.2f}±{r_row['errors_caught_std']:.2f} | "
            f"{e_row['errors_caught']} | "
            f"{h_row['errors_caught']} | "
            f"{h_row['estimated_time_saved_min']:.1f} |"
        )

    print("\n--- Table 3: Top-10 Hybrid Active Raman/AFM Queue Rows ---")
    print("| Rank | Role | Tile ID | Flake | Usability | Beam um^2 | Corb D | K | Reloc | Mh Dist | Disagr | Unc | GT Pur | GT Bleed |")
    print("|---:|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|")
    for c in top15_hybrid[:10]:
        print(
            f"| {c.priority_rank} | {c.queue_role} | {c.tile_id[:12]} | #{c.flake_id} | "
            f"{c.usability_score:.1f} | {c.beam_area_um2:.1f} | {c.corbino_diameter_um:.1f} | "
            f"{c.k_landmarks} | {'Y' if c.relocalization_ready else 'N'} | "
            f"{c.mahalanobis_1L_dist:.2f} | {c.detector_disagreement:.2f} | {c.uncertainty_score:.2f} | "
            f"{c.gt_1L_purity:.2f} | {c.gt_bleed_ratio:.2f} |"
        )

    print(f"\nSaved: {metrics_path}")
    print(f"Saved: {catalog_csv}")
    print(f"Saved: {queue_csv}")
    print(f"Saved: {fig_path}")
    print(f"Total wall time: {total_wall_s:.1f}s")


if __name__ == "__main__":
    main()
