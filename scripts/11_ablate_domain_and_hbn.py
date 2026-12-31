"""Day 9: Layer 1 cross-setup ablation, Layer 2B sweep & zero-code Real_hBN_Thin transfer (FIG-09).

Strictly ZERO edits to `src/`: proves material-agnostic architectural transfer by swapping
configuration and calibrated weights only.

Parts:
    A. Layer 1 flat-field chromatic normalization ablation (OFF vs. ON, Table B) on
       Real_GrapheneM_test_dedup (n=71) and Real_GrapheneL_test_dedup300 (n=300).
    B. Layer 2B widened operating-point sweep on MaskTerial across
       mahalanobis_max in [2.5, 3.5, 4.5, 6.0, inf] (Real_GrapheneH/test, 59 Touching-1L tiles).
    C. Zero-code transfer to Real_hBN_Thin (full 62-tile test split):
       - C1: Signed float32 Blue-channel contrast audit (C_B < 0 preserved)
       - C2: Pretrained MaskTerial-hBN (SEG_M2F_hBN_Thin + CLS_AMM_hBN_Thin [GMM] + PP_L2)
       - C3: Classical 4-class 2DMatGMM-hBN fitted on Real_hBN_Thin/train (73 tiles)
       - C4: End-to-end Layer 3A inscribed device geometry on detected thin hBN
    D. Publication-grade FIG-09 saved to results/benchmarks/domain_shift_and_hbn.png (150 DPI).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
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
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
from maskterial import MaskTerial, load_models
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
MATGMM_ROOT = REPO_ROOT / "third_party" / "2DMatGMM"
if str(MATGMM_ROOT) not in sys.path:
    sys.path.insert(0, str(MATGMM_ROOT))

from GMMDetector.Detector import MaterialDetector

from src.adapters import ScanTile, ZenodoMaskTerialAdapter
from src.detectors import (
    GMMFlakeDetector,
    MaskTerialDetector,
    UnetFlakeDetector,
    semantic_mask_to_instances,
)
from src.metrology import (
    NOMINAL_PIXEL_SIZE_UM,
    DeviceSpec,
    analyze_tile_metrology,
    detect_bulk_obstacle_mask,
)
from src.preflight import OpticalPreflightGate, PreflightResult, fit_background_plane
from src.terrace import SubFlakeTerraceDecomposer, compute_component_cleanliness

SEED = 42
MIN_AREA_PX = 50
PIXEL_SIZE_SOURCE = "nominal_0.25um_px"

TRAIN_VAL_SPLIT_JSON = REPO_ROOT / "results" / "unet" / "train_val_split.json"
EVAL_MANIFESTS_JSON = REPO_ROOT / "results" / "benchmarks" / "eval_manifests.json"
DAY4_BENCH_JSON = REPO_ROOT / "results" / "benchmarks" / "detector_benchmarks.json"
UNET_CKPT_PATH = REPO_ROOT / "weights" / "unet" / "best.pth"
TERRACE_PROFILE_PATH = REPO_ROOT / "weights" / "terrace" / "terrace_profile_graphene_h.json"

HBN_SEG_ROOT = REPO_ROOT / "weights" / "maskterial" / "SEG_M2F_hBN_Thin"
# NOTE: CLS_AMM_hBN_Thin holds contrast_dict.json, loc.npy, cov.npy (no model.pth);
# verified to load cleanly via cls_model_type="GMM".
HBN_CLS_ROOT = REPO_ROOT / "weights" / "maskterial" / "CLS_AMM_hBN_Thin"
PP_L2_ROOT = REPO_ROOT / "weights" / "maskterial" / "PP_L2_material_agnostic"
HBN_GMM_PATH = REPO_ROOT / "weights" / "gmm" / "gmm_hbn_thin.json"

CACHE_DIR = REPO_ROOT / "results" / "benchmarks" / "cache_day9"
OUT_JSON = REPO_ROOT / "results" / "benchmarks" / "day9_ablations_hbn.json"
OUT_FIG = REPO_ROOT / "results" / "benchmarks" / "domain_shift_and_hbn.png"


def _set_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _load_manifest_tiles(
    adapter: ZenodoMaskTerialAdapter, manifest_entry: dict[str, Any]
) -> list[ScanTile]:
    scan = adapter.load_scan(manifest_entry["split"], subset=manifest_entry["subset"])
    by_id = {t.tile_id: t for t in scan.tiles}
    return [by_id[tid] for tid in manifest_entry["tile_ids"]]


def _compute_pooled_metrics(
    gt_masks: list[np.ndarray],
    pred_masks: list[np.ndarray],
    class_ids: list[int],
    latencies_ms: list[float],
    peak_vram_alloc_mb: float,
    peak_vram_reserved_mb: float,
    min_area_px: int = MIN_AREA_PX,
) -> dict[str, Any]:
    """Compute exact pooled pixel + instance metrics matching Day 4B conventions."""
    tp = {c: 0 for c in class_ids}
    fp = {c: 0 for c in class_ids}
    fn = {c: 0 for c in class_ids}
    gt_1l_inst = 0
    pred_1l_inst = 0
    empty_total = 0
    empty_fp = 0
    bin_tp = bin_fp = bin_fn = 0

    for gt, pr in zip(gt_masks, pred_masks):
        for c in class_ids:
            g_c = gt == c
            p_c = pr == c
            tp[c] += int(np.count_nonzero(g_c & p_c))
            fp[c] += int(np.count_nonzero((~g_c) & p_c))
            fn[c] += int(np.count_nonzero(g_c & (~p_c)))

        g_bin = gt >= 1
        p_bin = pr >= 1
        bin_tp += int(np.count_nonzero(g_bin & p_bin))
        bin_fp += int(np.count_nonzero((~g_bin) & p_bin))
        bin_fn += int(np.count_nonzero(g_bin & (~p_bin)))

        gt_1l_inst += sum(
            1 for inst in semantic_mask_to_instances(gt, min_area_px=min_area_px) if inst.class_id == 1
        )
        n_pr_1l = sum(
            1 for inst in semantic_mask_to_instances(pr, min_area_px=min_area_px) if inst.class_id == 1
        )
        pred_1l_inst += n_pr_1l

        if int(gt.max()) == 0:
            empty_total += 1
            if n_pr_1l >= 1:
                empty_fp += 1

    per_class: dict[str, dict[str, Any]] = {}
    ious: list[float] = []
    f1s: list[float] = []
    for c in class_ids:
        t, f_p, f_n = tp[c], fp[c], fn[c]
        iou = float(t / (t + f_p + f_n)) if (t + f_p + f_n) > 0 else 0.0
        dice = float((2 * t) / (2 * t + f_p + f_n)) if (2 * t + f_p + f_n) > 0 else 0.0
        prec = float(t / (t + f_p)) if (t + f_p) > 0 else 0.0
        rec = float(t / (t + f_n)) if (t + f_n) > 0 else 0.0
        per_class[f"{c}L"] = {
            "iou": iou,
            "dice": dice,
            "f1": dice,
            "precision": prec,
            "recall": rec,
            "tp": int(t),
            "fp": int(f_p),
            "fn": int(f_n),
        }
        ious.append(iou)
        f1s.append(dice)

    b_iou = float(bin_tp / (bin_tp + bin_fp + bin_fn)) if (bin_tp + bin_fp + bin_fn) > 0 else 0.0
    b_dice = float((2 * bin_tp) / (2 * bin_tp + bin_fp + bin_fn)) if (2 * bin_tp + bin_fp + bin_fn) > 0 else 0.0
    b_prec = float(bin_tp / (bin_tp + bin_fp)) if (bin_tp + bin_fp) > 0 else 0.0
    b_rec = float(bin_tp / (bin_tp + bin_fn)) if (bin_tp + bin_fn) > 0 else 0.0

    lat = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(lat)) if lat.size else 0.0
    return {
        "num_tiles": len(gt_masks),
        "per_class": per_class,
        "iou_1L": per_class["1L"]["iou"],
        "dice_1L": per_class["1L"]["dice"],
        "f1_1L": per_class["1L"]["f1"],
        "precision_1L": per_class["1L"]["precision"],
        "recall_1L": per_class["1L"]["recall"],
        f"macro_iou_1_{max(class_ids)}": float(np.mean(ious)),
        f"macro_f1_1_{max(class_ids)}": float(np.mean(f1s)),
        "binary_any_flake": {
            "iou": b_iou,
            "dice": b_dice,
            "precision": b_prec,
            "recall": b_rec,
        },
        "instance_1L": {
            "min_area_px": int(min_area_px),
            "gt_1L_instances": int(gt_1l_inst),
            "pred_1L_instances": int(pred_1l_inst),
            "empty_tiles_total": int(empty_total),
            "empty_tiles_with_1L_fp": int(empty_fp),
            "empty_tile_fp_rate": float(empty_fp / empty_total) if empty_total > 0 else 0.0,
        },
        "runtime": {
            "mean_ms": mean_ms,
            "std_ms": float(np.std(lat)) if lat.size else 0.0,
            "median_ms": float(np.median(lat)) if lat.size else 0.0,
            "p95_ms": float(np.percentile(lat, 95)) if lat.size else 0.0,
            "fps": float(1000.0 / mean_ms) if mean_ms > 0 else 0.0,
            "peak_vram_alloc_mb": float(peak_vram_alloc_mb),
            "peak_vram_reserved_mb": float(peak_vram_reserved_mb),
        },
    }


def _compute_ref_bg_rgb(
    adapter: ZenodoMaskTerialAdapter, force: bool = False
) -> np.ndarray:
    """Compute leakage-free reference substrate RGB strictly on 372 Real_GrapheneH/train tiles."""
    cache_path = CACHE_DIR / "ref_bg_graphene_h.json"
    if cache_path.is_file() and not force:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        return np.asarray(data["ref_bg_rgb"], dtype=np.float32)

    tvs = json.loads(TRAIN_VAL_SPLIT_JSON.read_text(encoding="utf-8"))
    train_ids = set(tvs["train_tile_ids"])
    scan = adapter.load_scan("Real_GrapheneH", subset="train")
    train_tiles = [t for t in scan.tiles if t.tile_id in train_ids]
    assert len(train_tiles) == 372, f"Expected 372 train tiles, got {len(train_tiles)}"

    def _tile_bg_med(tile: ScanTile) -> np.ndarray:
        rgb = adapter.load_tile_image(tile)
        plane = fit_background_plane(rgb, downsample=8, n_iters=3, clip_sigma=2.0)
        return np.median(plane.reshape(-1, 3), axis=0).astype(np.float64)

    with ThreadPoolExecutor(max_workers=8) as ex:
        meds = list(
            tqdm(
                ex.map(_tile_bg_med, train_tiles),
                total=len(train_tiles),
                desc="Part A ref_bg_rgb (372 train tiles)",
            )
        )
    meds_arr = np.vstack(meds)
    ref_bg = np.median(meds_arr, axis=0).astype(np.float32)
    _write_json(
        cache_path,
        {
            "source_split": "Real_GrapheneH/train",
            "n_train_tiles": len(train_tiles),
            "ref_bg_rgb": [float(v) for v in ref_bg.tolist()],
            "per_tile_std_rgb": [float(v) for v in np.std(meds_arr, axis=0).tolist()],
        },
    )
    print(f"  ref_bg_rgb (Real_GrapheneH/train, n=372) = {[round(float(v), 2) for v in ref_bg]}")
    return ref_bg


def _flat_field_normalize(
    rgb_u8: np.ndarray, bg_plane: np.ndarray, ref_bg_rgb: np.ndarray
) -> np.ndarray:
    """Flat-field chromatic normalization aligning bare substrate to ref_bg_rgb."""
    rgb_f32 = rgb_u8.astype(np.float32)
    denom = np.maximum(bg_plane.astype(np.float32), 1.0)
    norm = (rgb_f32 / denom) * ref_bg_rgb.reshape(1, 1, 3)
    return np.clip(norm, 0.0, 255.0).astype(np.uint8)


def _run_part_a(
    adapter: ZenodoMaskTerialAdapter,
    manifests: dict[str, Any],
    day4_bench: dict[str, Any],
    force: bool = False,
) -> dict[str, Any]:
    print("\n=== PART A: Layer 1 Cross-Setup Optical Normalization Ablation (Table B) ===")
    ref_bg_rgb = _compute_ref_bg_rgb(adapter, force=force)
    gate = OpticalPreflightGate()
    eval_keys = ["Real_GrapheneM_test_dedup", "Real_GrapheneL_test_dedup300"]
    on_results: dict[str, dict[str, Any]] = {"Unet-GPU-AMP": {}, "MaskTerial": {}}

    # Pre-check which (detector, eval_key) jobs are uncached
    for det_name in ("Unet-GPU-AMP", "MaskTerial"):
        needed = [
            ek for ek in eval_keys
            if force or not (CACHE_DIR / f"partA_{det_name}__{ek}.json").is_file()
        ]
        if not needed:
            for ek in eval_keys:
                on_results[det_name][ek] = json.loads(
                    (CACHE_DIR / f"partA_{det_name}__{ek}.json").read_text(encoding="utf-8")
                )
            print(f"  [cache hit] {det_name} on {eval_keys}")
            continue

        print(f"  Loading {det_name} on CUDA for Layer 1 ON splits: {needed}...")
        if det_name == "Unet-GPU-AMP":
            det: Any = UnetFlakeDetector(UNET_CKPT_PATH, device="cuda", use_amp=True)
        else:
            det = MaskTerialDetector(device="cuda")

        try:
            # 1 untimed warmup tile
            first_tiles = _load_manifest_tiles(adapter, manifests[needed[0]])
            _ = det.predict(adapter.load_tile_image(first_tiles[0]))

            for ek in eval_keys:
                cpath = CACHE_DIR / f"partA_{det_name}__{ek}.json"
                if cpath.is_file() and not force:
                    on_results[det_name][ek] = json.loads(cpath.read_text(encoding="utf-8"))
                    continue
                tiles = _load_manifest_tiles(adapter, manifests[ek])
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()

                gt_masks: list[np.ndarray] = []
                pred_masks: list[np.ndarray] = []
                latencies: list[float] = []
                pf_latencies: list[float] = []

                for tile in tqdm(tiles, desc=f"A {det_name} ON [{ek}]"):
                    rgb = adapter.load_tile_image(tile)
                    gt = adapter.load_tile_mask(tile)
                    assert gt is not None
                    pf = gate.run(rgb)
                    rgb_norm = _flat_field_normalize(rgb, pf.bg_plane, ref_bg_rgb)
                    res = det.predict(rgb_norm)
                    gt_masks.append(gt)
                    pred_masks.append(res.semantic_mask)
                    latencies.append(float(res.latency_ms))
                    pf_latencies.append(float(pf.latency_ms))

                vram_alloc = (
                    float(torch.cuda.max_memory_allocated() / (1024 ** 2))
                    if torch.cuda.is_available()
                    else 0.0
                )
                vram_resv = (
                    float(torch.cuda.max_memory_reserved() / (1024 ** 2))
                    if torch.cuda.is_available()
                    else 0.0
                )
                metrics = _compute_pooled_metrics(
                    gt_masks, pred_masks, [1, 2, 3, 4], latencies, vram_alloc, vram_resv
                )
                metrics["detector_name"] = det_name
                metrics["eval_key"] = ek
                metrics["layer1_mode"] = "ON_flatfield_ref_bg"
                metrics["mean_preflight_ms"] = float(np.mean(pf_latencies)) if pf_latencies else 0.0
                _write_json(cpath, metrics)
                on_results[det_name][ek] = metrics
        finally:
            det.close()
            del det
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Build OFF vs ON comparison table
    comparisons: list[dict[str, Any]] = []
    for det_name in ("MaskTerial", "Unet-GPU-AMP"):
        for ek in eval_keys:
            off_m = day4_bench["results"][det_name][ek]
            on_m = on_results[det_name][ek]
            off_efp = float(off_m["instance_1L"]["empty_tile_fp_rate"] * 100.0)
            on_efp = float(on_m["instance_1L"]["empty_tile_fp_rate"] * 100.0)
            comparisons.append(
                {
                    "detector": det_name,
                    "eval_key": ek,
                    "num_tiles": int(on_m["num_tiles"]),
                    "off_iou_1L": float(off_m["iou_1L"]),
                    "on_iou_1L": float(on_m["iou_1L"]),
                    "delta_iou_1L": float(on_m["iou_1L"] - off_m["iou_1L"]),
                    "off_dice_1L": float(off_m["dice_1L"]),
                    "on_dice_1L": float(on_m["dice_1L"]),
                    "delta_dice_1L": float(on_m["dice_1L"] - off_m["dice_1L"]),
                    "off_macro_f1": float(off_m["macro_f1_1_4"]),
                    "on_macro_f1": float(on_m["macro_f1_1_4"]),
                    "delta_macro_f1": float(on_m["macro_f1_1_4"] - off_m["macro_f1_1_4"]),
                    "off_empty_fp_pct": off_efp,
                    "on_empty_fp_pct": on_efp,
                    "delta_empty_fp_pp": float(on_efp - off_efp),
                    "on_mean_ms": float(on_m["runtime"]["mean_ms"]),
                    "on_mean_preflight_ms": float(on_m["mean_preflight_ms"]),
                    "on_peak_vram_alloc_mb": float(on_m["runtime"]["peak_vram_alloc_mb"]),
                }
            )

    return {
        "ref_bg_rgb_graphene_h_train": [float(v) for v in ref_bg_rgb.tolist()],
        "comparisons": comparisons,
        "raw_on_metrics": on_results,
    }


def _find_touching_1l_tiles(
    adapter: ZenodoMaskTerialAdapter,
    tiles: list[ScanTile],
    radius_px: int = 5,
    min_area_px: int = MIN_AREA_PX,
) -> tuple[list[ScanTile], int]:
    ksize = 2 * radius_px + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    out: list[ScanTile] = []
    inst_total = 0
    for tile in tqdm(tiles, desc="Finding touching-1L tiles", leave=False):
        gt = adapter.load_tile_mask(tile)
        if gt is None:
            continue
        mono = (gt == 1).astype(np.uint8)
        thicker = (gt >= 2).astype(np.uint8)
        if not (np.any(mono) and np.any(thicker)):
            continue
        dilated = cv2.dilate(thicker, kernel, iterations=1)
        _n, lbls, stats, _ = cv2.connectedComponentsWithStats(mono, connectivity=8)
        adj = set(np.unique(lbls[dilated > 0]).tolist()) - {0}
        n_adj = sum(1 for lbl in adj if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_area_px)
        if n_adj > 0:
            out.append(tile)
            inst_total += n_adj
    out.sort(key=lambda t: t.tile_id)
    return out, int(inst_total)


def _eval_touching_metrics(
    tile_ids: list[str],
    gt_by_id: dict[str, np.ndarray],
    pred_by_id: dict[str, np.ndarray],
    min_area_px: int = MIN_AREA_PX,
) -> dict[str, Any]:
    tp = fp = fn = 0
    bleed_px = 0
    pred_1l_px = 0
    matched_inst = 0
    contam_inst = 0
    pred_inst = 0

    for tid in tile_ids:
        gt = gt_by_id[tid]
        pr = pred_by_id[tid]
        g1 = gt == 1
        g2p = gt >= 2
        p1 = pr == 1
        tp += int(np.count_nonzero(g1 & p1))
        fp += int(np.count_nonzero((~g1) & p1))
        fn += int(np.count_nonzero(g1 & (~p1)))
        bleed_px += int(np.count_nonzero(p1 & g2p))
        pred_1l_px += int(np.count_nonzero(p1))

        if np.any(p1):
            n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(p1.astype(np.uint8), connectivity=8)
            for lbl in range(1, n_lbl):
                if int(stats[lbl, cv2.CC_STAT_AREA]) < min_area_px:
                    continue
                pred_inst += 1
                comp = lbls == lbl
                if int(np.count_nonzero(comp & g1)) > 0:
                    matched_inst += 1
                    if int(np.count_nonzero(comp & g2p)) >= 50:
                        contam_inst += 1

    iou = float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else 0.0
    dice = float((2 * tp) / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    bleed_pct = float(100.0 * bleed_px / pred_1l_px) if pred_1l_px > 0 else 0.0
    merge_pct = float(100.0 * contam_inst / matched_inst) if matched_inst > 0 else 0.0
    return {
        "iou_1L": iou,
        "dice_1L": dice,
        "precision_1L": prec,
        "recall_1L": rec,
        "bleed_error_rate_pct": bleed_pct,
        "instance_merge_contamination_pct": merge_pct,
        "pred_1L_instances": int(pred_inst),
        "matched_1L_instances": int(matched_inst),
        "contaminated_1L_instances": int(contam_inst),
    }


def _run_part_b(adapter: ZenodoMaskTerialAdapter, force: bool = False) -> dict[str, Any]:
    print("\n=== PART B: Layer 2B Operating-Point Sweep on MaskTerial (59 Touching-1L) ===")
    cpath = CACHE_DIR / "partB_layer2b_sweep.json"
    if cpath.is_file() and not force:
        print("  [cache hit] partB_layer2b_sweep.json")
        return json.loads(cpath.read_text(encoding="utf-8"))

    scan_h = adapter.load_scan("Real_GrapheneH", subset="test")
    touching_tiles, n_inst = _find_touching_1l_tiles(adapter, scan_h.tiles)
    print(f"  Touching-1L subset: {len(touching_tiles)} tiles, {n_inst} GT 1L instances (>=50 px)")
    assert len(touching_tiles) == 59, f"Expected 59 touching tiles, got {len(touching_tiles)}"
    assert n_inst == 75, f"Expected 75 touching GT 1L instances, got {n_inst}"

    profile = json.loads(TERRACE_PROFILE_PATH.read_text(encoding="utf-8"))
    gate = OpticalPreflightGate()

    gt_by_id: dict[str, np.ndarray] = {}
    mt_raw_by_id: dict[str, np.ndarray] = {}
    pf_by_id: dict[str, PreflightResult] = {}
    dummy_u8 = np.zeros((1, 1, 3), dtype=np.uint8)
    dummy_f32 = np.zeros((1, 1, 3), dtype=np.float32)

    det = MaskTerialDetector(device="cuda")
    try:
        _ = det.predict(adapter.load_tile_image(touching_tiles[0]))
        for tile in tqdm(touching_tiles, desc="B MaskTerial raw (59 touching)"):
            rgb = adapter.load_tile_image(tile)
            gt = adapter.load_tile_mask(tile)
            assert gt is not None
            pf = gate.run(rgb)
            res = det.predict(rgb)
            gt_by_id[tile.tile_id] = gt
            mt_raw_by_id[tile.tile_id] = res.semantic_mask
            # Keep only contrast_map in RAM to stay well under 2 GB
            pf_by_id[tile.tile_id] = PreflightResult(
                devignetted_rgb=dummy_u8,
                contrast_map=pf.contrast_map,
                bg_plane=dummy_f32,
                focus_score=pf.focus_score,
                focus_ok=pf.focus_ok,
                vignetting_before_pct=pf.vignetting_before_pct,
                vignetting_after_pct=pf.vignetting_after_pct,
                clipped_fraction=pf.clipped_fraction,
                saturation_ok=pf.saturation_ok,
                passed=pf.passed,
                latency_ms=pf.latency_ms,
            )
    finally:
        det.close()
        del det
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    tile_ids = [t.tile_id for t in touching_tiles]
    rows: list[dict[str, Any]] = []

    off_m = _eval_touching_metrics(tile_ids, gt_by_id, mt_raw_by_id)
    off_m.update(
        {
            "label": "OFF (raw)",
            "mahalanobis_max": None,
            "stage_b_enabled": False,
            "n_splits": 0,
            "n_rejected": 0,
            "n_specks": 0,
            "mean_l2b_ms": 0.0,
        }
    )
    rows.append(off_m)

    for mh_val in (2.5, 3.5, 4.5, 6.0, float("inf")):
        is_inf = math.isinf(mh_val)
        dec = SubFlakeTerraceDecomposer(
            profile,
            mahalanobis_max=mh_val,
            min_rg_contrast=-1e9 if is_inf else None,
            split_std_thresh=0.04,
            min_terrace_step=0.055,
            min_area_px=MIN_AREA_PX,
            preflight_gate=gate,
        )
        refined_by_id: dict[str, np.ndarray] = {}
        n_splits = n_rej = n_specks = 0
        lats: list[float] = []
        for tid in tile_ids:
            dres = dec.decompose(dummy_u8, mt_raw_by_id[tid], preflight_result=pf_by_id[tid])
            refined_by_id[tid] = dres.refined_mask
            n_splits += dres.n_terrace_splits
            n_rej += dres.n_contrast_rejected
            n_specks += dres.n_specks_removed
            lats.append(dres.latency_ms)

        m = _eval_touching_metrics(tile_ids, gt_by_id, refined_by_id)
        m.update(
            {
                "label": "inf (Stage C only)" if is_inf else f"{mh_val:.1f}",
                "mahalanobis_max": "inf" if is_inf else float(mh_val),
                "stage_b_enabled": not is_inf,
                "n_splits": int(n_splits),
                "n_rejected": int(n_rej),
                "n_specks": int(n_specks),
                "mean_l2b_ms": float(np.mean(lats)) if lats else 0.0,
            }
        )
        rows.append(m)

    payload = {
        "touching_tiles": len(touching_tiles),
        "touching_gt_1L_instances": int(n_inst),
        "fixed_params": {
            "split_std_thresh": 0.04,
            "min_terrace_step": 0.055,
            "min_area_px": MIN_AREA_PX,
        },
        "sweep": rows,
    }
    _write_json(cpath, payload)
    return payload


def _fit_hbn_gmm_4class(
    adapter: ZenodoMaskTerialAdapter,
    train_tiles: list[ScanTile],
    out_path: Path,
    reg_covar: float = 1e-6,
    max_samples_per_class: int = 50000,
    bg_clip_abs: float = 0.08,
    seed: int = SEED,
) -> Path:
    """Fit 4-class (0=BG, 1=1L, 2=2L, 3=3L) BGR contrast Gaussians strictly on Real_hBN_Thin/train."""
    rng = np.random.default_rng(seed)
    class_ids = (0, 1, 2, 3)
    samples: dict[int, list[np.ndarray]] = {c: [] for c in class_ids}
    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    per_tile_bg_cap = max(200, int(np.ceil(max_samples_per_class / max(1, len(train_tiles)))) * 2)

    for tile in tqdm(train_tiles, desc="C3 Fitting 4-class GMM on hBN train (73 tiles)"):
        rgb = adapter.load_tile_image(tile)
        mask = adapter.load_tile_mask(tile)
        if mask is None:
            continue
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        bgr_blur = cv2.medianBlur(bgr, 5)
        mean_bg = MaterialDetector.get_mean_background_values_numba(bgr_blur).astype(np.float32)
        if np.any(mean_bg <= 1.0) or not np.all(np.isfinite(mean_bg)):
            fb = np.median(bgr_blur.reshape(-1, 3), axis=0).astype(np.float32)
            mean_bg = np.where((mean_bg <= 1.0) | ~np.isfinite(mean_bg), np.maximum(fb, 1.0), mean_bg)
        contrast_bgr = MaterialDetector.calculate_contrast_image(bgr_blur, mean_bg)

        bg_coords = np.argwhere(mask == 0)
        if bg_coords.shape[0] > 0:
            if bg_coords.shape[0] > per_tile_bg_cap:
                pick = rng.choice(bg_coords.shape[0], size=per_tile_bg_cap, replace=False)
                bg_coords = bg_coords[pick]
            bg_c = contrast_bgr[bg_coords[:, 0], bg_coords[:, 1]]
            bare = np.all(np.abs(bg_c) <= bg_clip_abs, axis=1)
            if np.any(bare):
                samples[0].append(bg_c[bare].astype(np.float64))

        for cid in (1, 2, 3):
            bm = (mask == cid).astype(np.uint8)
            if not np.any(bm):
                continue
            eroded = cv2.erode(bm, erode_k, iterations=1)
            use_m = eroded if int(np.count_nonzero(eroded)) >= 10 else bm
            pts = contrast_bgr[use_m > 0].astype(np.float64)
            if pts.shape[0] > 0:
                samples[cid].append(pts)

    contrast_dict: dict[str, Any] = {}
    for cid in class_ids:
        arr = np.vstack(samples[cid])
        if arr.shape[0] > max_samples_per_class:
            arr = arr[rng.choice(arr.shape[0], size=max_samples_per_class, replace=False)]
        if arr.shape[0] >= 100:
            lo = np.percentile(arr, 1.0, axis=0)
            hi = np.percentile(arr, 99.0, axis=0)
            keep = np.all((arr >= lo) & (arr <= hi), axis=1)
            if int(np.sum(keep)) >= 50:
                arr = arr[keep]
        mu = np.mean(arr, axis=0)
        cov = np.cov(arr, rowvar=False) + reg_covar * np.eye(3, dtype=np.float64)
        _ = np.linalg.cholesky(cov)
        contrast_dict[str(cid)] = {
            "contrast": {"b": float(mu[0]), "g": float(mu[1]), "r": float(mu[2])},
            "covariance_matrix": [[float(v) for v in row] for row in cov.tolist()],
            "n_samples_used": int(arr.shape[0]),
        }
    _write_json(out_path, contrast_dict)
    return out_path


def _predict_maskterial_hbn_mask(
    model: MaskTerial, rgb_u8: np.ndarray
) -> tuple[np.ndarray, float, list[str]]:
    bgr_u8 = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    flakes = model.predict(bgr_u8)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    lat_ms = float((time.perf_counter() - t0) * 1000.0)

    h, w, _ = rgb_u8.shape
    label_map = {"1": 1, "2": 2, "3": 3}
    mapped: list[tuple[float, int, Any]] = []
    unexpected: list[str] = []
    for fl in flakes:
        raw_lbl = str(fl.thickness).strip()
        cid = label_map.get(raw_lbl)
        if cid is None:
            unexpected.append(raw_lbl)
            continue
        conf = float(np.clip(1.0 - float(fl.false_positive_probability), 0.0, 1.0))
        mapped.append((conf, cid, fl))
    mapped.sort(key=lambda item: item[0])

    sem = np.zeros((h, w), dtype=np.uint8)
    for _conf, cid, fl in mapped:
        fm = fl.mask
        if isinstance(fm, torch.Tensor):
            fm = fm.cpu().numpy()
        sem[np.asarray(fm, dtype=bool)] = np.uint8(cid)
    return sem, lat_ms, unexpected


def _run_part_c(
    adapter: ZenodoMaskTerialAdapter, force: bool = False
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    print("\n=== PART C: Zero-Code Material-Agnostic Transfer to Real_hBN_Thin (n=62 test) ===")
    scan_train = adapter.load_scan("Real_hBN_Thin", subset="train")
    scan_test = adapter.load_scan("Real_hBN_Thin", subset="test")
    test_tiles = scan_test.tiles
    print(f"  Real_hBN_Thin counts: train={len(scan_train.tiles)}, test={len(test_tiles)}")

    gate = OpticalPreflightGate()
    gt_masks: list[np.ndarray] = []
    rgb_list: list[np.ndarray] = []
    pf_list: list[PreflightResult] = []

    # C1: Signed Blue-channel contrast audit (float32, zero uint8 underflow)
    blue_samples: dict[str, list[np.ndarray]] = {"1L": [], "2L": [], "3L": [], "all_hbn": []}
    for tile in tqdm(test_tiles, desc="C1 hBN Blue contrast audit (62 test tiles)"):
        rgb = adapter.load_tile_image(tile)
        gt = adapter.load_tile_mask(tile)
        assert gt is not None
        pf = gate.run(rgb)
        rgb_list.append(rgb)
        gt_masks.append(gt)
        pf_list.append(pf)

        c_b = pf.contrast_map[:, :, 2].astype(np.float64)
        for cid, key in ((1, "1L"), (2, "2L"), (3, "3L")):
            m = gt == cid
            if np.any(m):
                blue_samples[key].append(c_b[m])
        m_all = gt >= 1
        if np.any(m_all):
            blue_samples["all_hbn"].append(c_b[m_all])

    blue_stats: dict[str, dict[str, Any]] = {}
    for key, chunks in blue_samples.items():
        vals = np.concatenate(chunks) if chunks else np.array([], dtype=np.float64)
        blue_stats[key] = {
            "n_pixels": int(vals.size),
            "min": float(np.min(vals)) if vals.size else 0.0,
            "p05": float(np.percentile(vals, 5)) if vals.size else 0.0,
            "median": float(np.median(vals)) if vals.size else 0.0,
            "mean": float(np.mean(vals)) if vals.size else 0.0,
            "p95": float(np.percentile(vals, 95)) if vals.size else 0.0,
            "pct_negative": float(100.0 * np.mean(vals < 0.0)) if vals.size else 0.0,
        }
        print(
            f"  C1 Blue C_B [{key}]: min={blue_stats[key]['min']:+.4f}, "
            f"p05={blue_stats[key]['p05']:+.4f}, med={blue_stats[key]['median']:+.4f}, "
            f"neg%={blue_stats[key]['pct_negative']:.1f}%"
        )
    for k in ("1L", "2L", "3L"):
        assert blue_stats[k]["median"] < 0.0, f"Expected negative median C_B for hBN {k}!"

    # C2: Pretrained MaskTerial-hBN (CLS_AMM_hBN_Thin loads as GMM head!)
    mt_masks_npz = CACHE_DIR / "partC_maskterial_hbn_masks.npz"
    mt_json = CACHE_DIR / "partC_maskterial_hbn.json"
    if mt_json.is_file() and mt_masks_npz.is_file() and not force:
        print("  [cache hit] partC_maskterial_hbn")
        mt_metrics = json.loads(mt_json.read_text(encoding="utf-8"))
        npz_data = np.load(mt_masks_npz)
        mt_preds = [npz_data[t.tile_id] for t in test_tiles]
    else:
        seg_m, cls_m, pp_m = load_models(
            seg_model_type="M2F",
            seg_model_root=str(HBN_SEG_ROOT),
            cls_model_type="GMM",
            cls_model_root=str(HBN_CLS_ROOT),
            pp_model_type="L2",
            pp_model_root=str(PP_L2_ROOT),
            device="cuda",
        )
        mt_hbn = MaskTerial(
            segmentation_model=seg_m,
            classification_model=cls_m,
            postprocessing_model=pp_m,
            score_threshold=0.3,
            min_class_occupancy=0.5,
            size_threshold=200,
            device="cuda",
        )
        try:
            _ = _predict_maskterial_hbn_mask(mt_hbn, rgb_list[0])
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            mt_preds = []
            mt_lats: list[float] = []
            unexpected_all: set[str] = set()
            for rgb in tqdm(rgb_list, desc="C2 MaskTerial-hBN (62 test tiles)"):
                pm, lms, unexp = _predict_maskterial_hbn_mask(mt_hbn, rgb)
                mt_preds.append(pm)
                mt_lats.append(lms)
                unexpected_all.update(unexp)
            vram_alloc = (
                float(torch.cuda.max_memory_allocated() / (1024 ** 2))
                if torch.cuda.is_available()
                else 0.0
            )
            vram_resv = (
                float(torch.cuda.max_memory_reserved() / (1024 ** 2))
                if torch.cuda.is_available()
                else 0.0
            )
        finally:
            del mt_hbn, seg_m, cls_m, pp_m
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        mt_metrics = _compute_pooled_metrics(
            gt_masks, mt_preds, [1, 2, 3], mt_lats, vram_alloc, vram_resv
        )
        mt_metrics["detector_name"] = "MaskTerial-hBN (M2F+GMM+L2)"
        mt_metrics["cls_model_type_used"] = "GMM"
        mt_metrics["cls_weights_dir"] = "weights/maskterial/CLS_AMM_hBN_Thin"
        mt_metrics["unexpected_thickness_labels"] = sorted(unexpected_all)
        _write_json(mt_json, mt_metrics)
        np.savez_compressed(
            mt_masks_npz, **{t.tile_id: m for t, m in zip(test_tiles, mt_preds)}
        )

    # C3: Classical 4-class 2DMatGMM-hBN fitted strictly on Real_hBN_Thin/train
    if force or not HBN_GMM_PATH.is_file():
        _fit_hbn_gmm_4class(adapter, scan_train.tiles, HBN_GMM_PATH)

    gmm_json = CACHE_DIR / "partC_gmm_hbn.json"
    if gmm_json.is_file() and not force:
        print("  [cache hit] partC_gmm_hbn")
        gmm_metrics = json.loads(gmm_json.read_text(encoding="utf-8"))
    else:
        gmm_det = GMMFlakeDetector.load(HBN_GMM_PATH, fp_model_path=None)
        try:
            gmm_preds: list[np.ndarray] = []
            gmm_lats: list[float] = []
            for rgb in tqdm(rgb_list, desc="C3 2DMatGMM-hBN CPU (62 test tiles)"):
                res = gmm_det.predict(rgb)
                gmm_preds.append(res.semantic_mask)
                gmm_lats.append(float(res.latency_ms))
        finally:
            gmm_det.close()
        gmm_metrics = _compute_pooled_metrics(
            gt_masks, gmm_preds, [1, 2, 3], gmm_lats, 0.0, 0.0
        )
        gmm_metrics["detector_name"] = "2DMatGMM-hBN (4-class, no FP LR)"
        gmm_metrics["gmm_weights_path"] = str(HBN_GMM_PATH)
        _write_json(gmm_json, gmm_metrics)

    # C4: Material-agnostic Layer 3A inscribed device geometry on MaskTerial-hBN class 1
    spec = DeviceSpec()
    all_reps = []
    showcase_candidates: list[dict[str, Any]] = []
    for tile, rgb, gt, pr, pf in zip(test_tiles, rgb_list, gt_masks, mt_preds, pf_list):
        if not np.any(pr == 1):
            continue
        bulk_mask = detect_bulk_obstacle_mask(rgb, pf, pr, min_obstacle_area_px=MIN_AREA_PX)
        reps = analyze_tile_metrology(
            tile_id=tile.tile_id,
            rgb_u8=rgb,
            clean_1L_components=None,
            refined_mask_u8=pr,
            preflight_result=pf,
            pixel_size_um=NOMINAL_PIXEL_SIZE_UM,
            spec=spec,
            min_area_px=MIN_AREA_PX,
            precomputed_obstacle_mask=bulk_mask,
        )
        all_reps.extend(reps)
        if reps:
            top = reps[0]
            bx0, by0, bx1, by1 = top.bbox_xyxy
            # Measure purity and median Blue contrast on the detected 1L component inside bbox
            comp_m = pr[by0:by1, bx0:bx1] == 1
            gt_crop = gt[by0:by1, bx0:bx1]
            purity = float(np.sum(comp_m & (gt_crop == 1)) / max(int(np.sum(comp_m)), 1))
            c_b_vals = pf.contrast_map[by0:by1, bx0:bx1, 2][comp_m]
            c_b_med = float(np.median(c_b_vals)) if c_b_vals.size else 0.0
            showcase_candidates.append(
                {
                    "tile_id": tile.tile_id,
                    "rgb": rgb,
                    "pred_mask": pr,
                    "gt_mask": gt,
                    "contrast_blue": pf.contrast_map[:, :, 2],
                    "report": top,
                    "gt_1L_purity": purity,
                    "median_c_b": c_b_med,
                }
            )

    usable_reps = [r for r in all_reps if r.is_device_usable]
    layer3a_summary = {
        "pixel_size_um": NOMINAL_PIXEL_SIZE_UM,
        "pixel_size_source": PIXEL_SIZE_SOURCE,
        "detected_1L_flakes": len(all_reps),
        "device_usable_1L_flakes": len(usable_reps),
        "usable_fraction": float(len(usable_reps) / len(all_reps)) if all_reps else 0.0,
        "mean_area_um2": float(np.mean([r.area_um2 for r in all_reps])) if all_reps else 0.0,
        "median_area_um2": float(np.median([r.area_um2 for r in all_reps])) if all_reps else 0.0,
        "mean_beam_area_um2": float(np.mean([r.inscribed_beam.area_um2 for r in all_reps])) if all_reps else 0.0,
        "median_beam_area_um2": float(np.median([r.inscribed_beam.area_um2 for r in all_reps])) if all_reps else 0.0,
        "mean_corbino_diameter_um": float(np.mean([r.inscribed_circle.diameter_um for r in all_reps])) if all_reps else 0.0,
        "mean_bulk_clearance_um": float(np.mean([r.bulk_clearance_um for r in all_reps])) if all_reps else 0.0,
    }

    # Pick top 2 clean thin-hBN showcase tiles (prefer high purity, negative C_B, large beam/score)
    showcase_candidates.sort(
        key=lambda d: (
            d["gt_1L_purity"] >= 0.70,
            d["median_c_b"] < -0.02,
            d["report"].is_device_usable,
            d["report"].area_um2,
            d["report"].usability_score,
        ),
        reverse=True,
    )
    chosen_showcase = showcase_candidates[:2]

    part_c_payload = {
        "split": "Real_hBN_Thin/test",
        "n_train_tiles": len(scan_train.tiles),
        "n_test_tiles": len(test_tiles),
        "classes": {"0": "BG", "1": "1-Layer", "2": "2-Layer", "3": "3-Layer"},
        "signed_blue_contrast_audit": blue_stats,
        "maskterial_hbn": mt_metrics,
        "gmm_hbn": gmm_metrics,
        "layer3a_thin_hbn_metrology": layer3a_summary,
        "showcase_tiles": [
            {
                "tile_id": d["tile_id"],
                "flake_id": int(d["report"].flake_id),
                "area_um2": float(d["report"].area_um2),
                "beam_length_um": float(d["report"].inscribed_beam.length_um),
                "beam_width_um": float(d["report"].inscribed_beam.width_um),
                "corbino_diameter_um": float(d["report"].inscribed_circle.diameter_um),
                "gt_1L_purity": float(d["gt_1L_purity"]),
                "median_blue_contrast": float(d["median_c_b"]),
                "is_device_usable": bool(d["report"].is_device_usable),
            }
            for d in chosen_showcase
        ],
    }
    return part_c_payload, chosen_showcase


def _draw_scale_bar(
    ax: plt.Axes, view_w_px: float, view_h_px: float, pixel_size_um: float = NOMINAL_PIXEL_SIZE_UM
) -> None:
    target_um = 0.22 * view_w_px * pixel_size_um
    bar_um = float(min([1, 2, 5, 10, 20, 25, 50], key=lambda c: abs(c - target_um)))
    bar_px = bar_um / pixel_size_um
    x1 = view_w_px * 0.94
    x0 = x1 - bar_px
    y = view_h_px * 0.91
    ax.plot([x0, x1], [y, y], color="black", lw=4.5, solid_capstyle="butt", zorder=9)
    ax.plot([x0, x1], [y, y], color="white", lw=2.2, solid_capstyle="butt", zorder=10)
    ax.text(
        0.5 * (x0 + x1), y - view_h_px * 0.035, f"{bar_um:.0f} um",
        ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="white",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#111111", edgecolor="none", alpha=0.75),
        zorder=11,
    )


def _render_fig09(
    part_a: dict[str, Any],
    showcase: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Render publication-grade 2-panel FIG-09 (150 DPI) with zero overlaps."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(17.6, 6.9), dpi=150, facecolor="white")
    outer = gridspec.GridSpec(
        1, 2, width_ratios=[1.06, 1.14], wspace=0.18,
        left=0.055, right=0.945, top=0.82, bottom=0.15,
    )

    # --- LEFT PANEL: Layer 1 Optical Normalization Ablation (Table B) ---
    ax_l = fig.add_subplot(outer[0, 0])
    comps = part_a["comparisons"]
    # Order: MaskTerial (H->M), MaskTerial (H->L), U-Net GPU (H->M), U-Net GPU (H->L)
    labels = [
        "MaskTerial\n(H→M dedup,\nn=71)",
        "MaskTerial\n(H→L dedup,\nn=300)",
        "U-Net GPU\n(H→M dedup,\nn=71)",
        "U-Net GPU\n(H→L dedup,\nn=300)",
    ]
    x = np.arange(len(comps))
    bw = 0.35
    off_d = [c["off_dice_1L"] for c in comps]
    on_d = [c["on_dice_1L"] for c in comps]

    b_off = ax_l.bar(x - bw / 2, off_d, width=bw, color="#78909C", edgecolor="#37474F", lw=0.9, label="OFF (Raw RGB)")
    b_on = ax_l.bar(x + bw / 2, on_d, width=bw, color="#00897B", edgecolor="#004D40", lw=0.9, label="ON (Layer 1 Flat-Field)")

    ax_l.set_ylim(0, 1.17)
    for bo, bn, c in zip(b_off, b_on, comps):
        ax_l.text(bo.get_x() + bo.get_width() / 2, bo.get_height() + 0.018, f"{bo.get_height():.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#37474F")
        ax_l.text(bn.get_x() + bn.get_width() / 2, bn.get_height() + 0.018, f"{bn.get_height():.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#004D40")
        d_iou = c["delta_iou_1L"]
        d_efp = c["delta_empty_fp_pp"]
        pill_color = "#E8F5E9" if d_iou > 0.002 else ("#FFEBEE" if d_iou < -0.002 else "#F5F5F5")
        edge_color = "#43A047" if d_iou > 0.002 else ("#E53935" if d_iou < -0.002 else "#BDBDBD")
        pill_y = max(bo.get_height(), bn.get_height()) + 0.095
        ax_l.text(
            bo.get_x() + bw, pill_y,
            f"ΔIoU={d_iou:+.3f}\nΔFP={d_efp:+.1f} pp",
            ha="center", va="bottom", fontsize=6.9, color="#1A202C",
            bbox=dict(boxstyle="round,pad=0.18", facecolor=pill_color, edgecolor=edge_color, lw=0.8),
        )

    ax_l.set_xticks(x)
    ax_l.set_xticklabels(labels, fontsize=8.6)
    ax_l.set_ylabel("Pooled 1-Layer Dice (F1)", fontsize=10.2, fontweight="bold")
    ax_l.set_title("A. Layer 1 Flat-Field Normalization Ablation (Table B)", fontsize=11.0, fontweight="bold", pad=12)
    ax_l.grid(axis="y", ls="--", alpha=0.45)
    ax_l.set_axisbelow(True)
    ax_l.legend(loc="upper right", fontsize=8.4, framealpha=0.95)

    # --- RIGHT PANEL: 2x2 Real_hBN_Thin Transfer Showcase + Diverging Blue Contrast ---
    right_gs = gridspec.GridSpecFromSubplotSpec(
        2, 3, subplot_spec=outer[0, 1], width_ratios=[1.0, 1.0, 0.06],
        hspace=0.28, wspace=0.10,
    )
    norm = mcolors.TwoSlopeNorm(vmin=-0.25, vcenter=0.0, vmax=0.25)
    im_cb = None

    for col_i in range(min(2, len(showcase))):
        item = showcase[col_i]
        rgb = item["rgb"]
        pr = item["pred_mask"]
        c_b = item["contrast_blue"]
        rep = item["report"]
        h, w = rgb.shape[:2]
        bx0, by0, bx1, by1 = rep.bbox_xyxy
        side = min(max(160, int(round(2.1 * max(bx1 - bx0, by1 - by0)))), h, w)
        cx, cy = rep.centroid_xy
        x0 = max(0, min(int(round(cx - side / 2.0)), w - side))
        y0 = max(0, min(int(round(cy - side / 2.0)), h - side))
        x1, y1 = x0 + side, y0 + side

        # Top row: RGB + Layer 3A inscribed device overlay
        ax_top = fig.add_subplot(right_gs[0, col_i])
        crop_rgb = rgb[y0:y1, x0:x1].copy()
        crop_1l = (pr[y0:y1, x0:x1] == 1).astype(np.uint8)
        cnts, _ = cv2.findContours(crop_1l, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if cnts:
            cv2.drawContours(crop_rgb, cnts, -1, (0, 229, 255), thickness=2)
        ax_top.imshow(crop_rgb)
        beam = rep.inscribed_beam
        if beam.corners_xy:
            pts = np.asarray(beam.corners_xy, dtype=np.float64) - np.array([x0, y0])
            ax_top.add_patch(mpatches.Polygon(pts, closed=True, facecolor="none", edgecolor="#76FF03", lw=2.0, zorder=5))
        circ = rep.inscribed_circle
        if circ.radius_px > 0.5:
            ax_top.add_patch(
                mpatches.Circle(
                    (circ.center_xy[0] - x0, circ.center_xy[1] - y0),
                    radius=circ.radius_px, facecolor="none", edgecolor="#FF4081", ls="--", lw=1.8, zorder=6,
                )
            )
        ax_top.set_xlim(0, side)
        ax_top.set_ylim(side, 0)
        ax_top.set_xticks([])
        ax_top.set_yticks([])
        ax_top.set_title(
            f"hBN #{col_i+1}: {item['tile_id'][:8]}.. | Beam {beam.length_um:.1f}×{beam.width_um:.1f} um, D={circ.diameter_um:.1f} um",
            fontsize=8.2, fontweight="bold", pad=5,
        )
        _draw_scale_bar(ax_top, float(side), float(side))

        # Bottom row: Diverging signed Blue contrast heatmap centered at 0
        ax_bot = fig.add_subplot(right_gs[1, col_i])
        crop_cb = c_b[y0:y1, x0:x1]
        im_cb = ax_bot.imshow(crop_cb, cmap="RdBu_r", norm=norm)
        if cnts:
            for cnt in cnts:
                pts_c = cnt.reshape(-1, 2)
                ax_bot.plot(pts_c[:, 0], pts_c[:, 1], color="#00E5FF", lw=1.3)
        ax_bot.set_xlim(0, side)
        ax_bot.set_ylim(side, 0)
        ax_bot.set_xticks([])
        ax_bot.set_yticks([])
        ax_bot.set_title(
            f"Signed C_B Heatmap (med={item['median_c_b']:+.3f}, GT pur={item['gt_1L_purity']*100:.0f}%)",
            fontsize=8.1, fontweight="bold", pad=5,
        )
        _draw_scale_bar(ax_bot, float(side), float(side))

    if im_cb is not None:
        cax = fig.add_subplot(right_gs[:, 2])
        cbar = fig.colorbar(im_cb, cax=cax)
        cbar.set_label("Signed Blue Contrast C_B  (<0 = brighter hBN)", fontsize=8.8, fontweight="bold")
        cbar.ax.tick_params(labelsize=8.0)

    # Panel B heading placed centered above the right 2x2 sub-grid
    fig.text(
        0.715, 0.875,
        "B. Zero-Code Real_hBN_Thin Transfer & Layer 3A Metrology (Negative C_B Preserved)",
        ha="center", va="center", fontsize=11.0, fontweight="bold",
    )
    fig.suptitle(
        "Day 9: Cross-Setup Optical Normalization Ablation & Material-Agnostic Real_hBN_Thin Transfer (FIG-09)",
        fontsize=13.4, fontweight="bold", y=0.955,
    )
    fig.text(
        0.5, 0.04,
        "Zero src/ edits | Leakage-free eval_manifests.json & ref_bg_rgb (GrapheneH/train, n=372) | Cyan: 1L hBN, Lime: Inscribed Beam, Magenta: Corbino Disk | Scale: 0.25 um/px (nominal)",
        ha="center", va="center", fontsize=8.0, color="#455A64",
    )
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Recompute all cached Day 9 results.")
    args = parser.parse_args()

    _set_seeds(SEED)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    adapter = ZenodoMaskTerialAdapter()
    manifests = json.loads(EVAL_MANIFESTS_JSON.read_text(encoding="utf-8"))["manifests"]
    day4_bench = json.loads(DAY4_BENCH_JSON.read_text(encoding="utf-8"))

    part_a = _run_part_a(adapter, manifests, day4_bench, force=args.force)
    part_b = _run_part_b(adapter, force=args.force)
    part_c, showcase = _run_part_c(adapter, force=args.force)

    fig_path = _render_fig09(part_a, showcase, OUT_FIG)
    wall_s = float(time.perf_counter() - t0)

    summary_payload = {
        "seed": SEED,
        "pixel_size_um": NOMINAL_PIXEL_SIZE_UM,
        "pixel_size_source": PIXEL_SIZE_SOURCE,
        "zero_src_edits": True,
        "part_a_layer1_ablation": part_a,
        "part_b_layer2b_sweep": part_b,
        "part_c_real_hbn_thin": part_c,
        "figure_path": str(fig_path),
        "total_wall_s": wall_s,
    }
    _write_json(OUT_JSON, summary_payload)

    # --- Print Three Concise Aligned Markdown Tables ---
    print("\n--- Table 1 (Table B): Layer 1 Flat-Field Normalization Ablation (OFF vs ON) ---")
    print("| Detector | Eval Split (n) | 1L IoU OFF→ON (Δ) | 1L Dice OFF→ON (Δ) | Macro F1 OFF→ON (Δ) | Empty FP% OFF→ON (Δ pp) | L1 ms |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for c in part_a["comparisons"]:
        print(
            f"| {c['detector']} | {c['eval_key']} ({c['num_tiles']}) | "
            f"{c['off_iou_1L']:.4f}→{c['on_iou_1L']:.4f} ({c['delta_iou_1L']:+.4f}) | "
            f"{c['off_dice_1L']:.4f}→{c['on_dice_1L']:.4f} ({c['delta_dice_1L']:+.4f}) | "
            f"{c['off_macro_f1']:.4f}→{c['on_macro_f1']:.4f} ({c['delta_macro_f1']:+.4f}) | "
            f"{c['off_empty_fp_pct']:.1f}→{c['on_empty_fp_pct']:.1f} ({c['delta_empty_fp_pp']:+.1f}) | "
            f"{c['on_mean_preflight_ms']:.0f} |"
        )

    print("\n--- Table 2: Layer 2B mahalanobis_max Operating-Point Sweep (MaskTerial, 59 Touching-1L) ---")
    print("| mahalanobis_max | 1L IoU | 1L Dice | Precision | Recall | Bleed% | Merge Contam% | Splits | Rejected | Specks |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in part_b["sweep"]:
        print(
            f"| {r['label']} | {r['iou_1L']:.4f} | {r['dice_1L']:.4f} | {r['precision_1L']:.3f} | "
            f"{r['recall_1L']:.3f} | {r['bleed_error_rate_pct']:.2f}% | "
            f"{r['instance_merge_contamination_pct']:.1f}% | {r['n_splits']} | {r['n_rejected']} | {r['n_specks']} |"
        )

    print("\n--- Table 3: Zero-Code Real_hBN_Thin Transfer Benchmark (n=62 Test Tiles) ---")
    print("| Model | 1L IoU | 1L Dice | 1L P / R | Macro F1 (1–3L) | Bin ≥1L Dice | Empty FP% | ms/tile | Peak VRAM |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in (part_c["maskterial_hbn"], part_c["gmm_hbn"]):
        print(
            f"| {m['detector_name']} | {m['iou_1L']:.4f} | {m['dice_1L']:.4f} | "
            f"{m['precision_1L']:.3f} / {m['recall_1L']:.3f} | {m['macro_f1_1_3']:.4f} | "
            f"{m['binary_any_flake']['dice']:.4f} | {m['instance_1L']['empty_tile_fp_rate']*100:.1f}% | "
            f"{m['runtime']['mean_ms']:.1f} | {m['runtime']['peak_vram_alloc_mb']:.1f} MB |"
        )
    l3 = part_c["layer3a_thin_hbn_metrology"]
    print(
        f"Layer 3A thin-hBN (class 1, nominal 0.25 um/px): {l3['detected_1L_flakes']} detected, "
        f"{l3['device_usable_1L_flakes']} usable ({l3['usable_fraction']*100:.1f}%), "
        f"mean beam={l3['mean_beam_area_um2']:.1f} um^2, mean Corb D={l3['mean_corbino_diameter_um']:.2f} um, "
        f"mean bulk clr={l3['mean_bulk_clearance_um']:.1f} um"
    )
    print(f"\nSaved: {OUT_JSON}")
    print(f"Saved: {fig_path}")
    print(f"Total wall time: {wall_s:.1f}s")


if __name__ == "__main__":
    main()
