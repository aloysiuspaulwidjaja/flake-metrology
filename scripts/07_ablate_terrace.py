"""Day 5: Layer 2B Terrace & Cleanliness Decomposer ablation + FIG-06 proof figure.

1. Calibrates 1L optical contrast profile strictly on Real_GrapheneH/train (372 tiles).
2. Tunes/validates thresholds strictly on Real_GrapheneH/val (66 tiles) before test.
3. Evaluates Layer 2B OFF vs ON sequentially for Unet-GPU-AMP and MaskTerial on:
   - Subset 1: Touching-1L test tiles (Real_GrapheneH/test, 1L >= 50px within 5px of >=2L)
   - Subset 2: Real_GrapheneH_test_onnx100 (100 stratified tiles from eval_manifests.json)

Outputs:
    - weights/terrace/terrace_profile_graphene_h.json
    - results/benchmarks/terrace_ablation.json
    - results/benchmarks/terrace_ablation.png (150 DPI, FIG-06)
"""

from __future__ import annotations

import gc
import json
import random
import sys
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.adapters import ScanTile, ZenodoMaskTerialAdapter
from src.detectors import (
    BaseDetector,
    MaskTerialDetector,
    UnetFlakeDetector,
    semantic_mask_to_instances,
)
from src.preflight import OpticalPreflightGate, PreflightResult
from src.terrace import (
    SubFlakeTerraceDecomposer,
    TerraceCalibrator,
    compute_component_cleanliness,
)

SEED = 42
MIN_AREA_PX = 50
SPLIT_JSON = REPO_ROOT / "results" / "unet" / "train_val_split.json"
MANIFESTS_JSON = REPO_ROOT / "results" / "benchmarks" / "eval_manifests.json"
PROFILE_PATH = REPO_ROOT / "weights" / "terrace" / "terrace_profile_graphene_h.json"
UNET_CKPT_PATH = REPO_ROOT / "weights" / "unet" / "best.pth"
OUT_JSON = REPO_ROOT / "results" / "benchmarks" / "terrace_ablation.json"
OUT_FIG = REPO_ROOT / "results" / "benchmarks" / "terrace_ablation.png"

CLASS_COLORS_RGB: dict[int, tuple[int, int, int]] = {
    1: (0, 229, 255),   # 1-Layer: cyan
    2: (255, 214, 0),   # 2-Layer: yellow
    3: (255, 109, 0),   # 3-Layer: orange
    4: (255, 23, 68),   # 4-Layer: red-pink
}
CLASS_NAMES = {1: "1-Layer", 2: "2-Layer", 3: "3-Layer", 4: "4-Layer"}


def find_touching_1L_tiles(
    adapter: ZenodoMaskTerialAdapter,
    tiles: list[ScanTile],
    radius_px: int = 5,
    min_area_px: int = MIN_AREA_PX,
) -> tuple[list[ScanTile], int]:
    """Select test tiles with >=1 GT 1L component (>=min_area_px) within radius_px of >=2L."""
    ksize = 2 * radius_px + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    touching_tiles: list[ScanTile] = []
    touching_inst_total = 0

    for tile in tqdm(tiles, desc="Finding touching-1L test tiles", leave=False):
        gt = adapter.load_tile_mask(tile)
        if gt is None:
            continue
        mono = (gt == 1).astype(np.uint8)
        thicker = (gt >= 2).astype(np.uint8)
        if not (np.any(mono) and np.any(thicker)):
            continue
        dilated = cv2.dilate(thicker, kernel, iterations=1)
        n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(mono, connectivity=8)
        adj_labels = set(np.unique(lbls[dilated > 0]).tolist()) - {0}
        n_adj = sum(
            1 for lbl in adj_labels if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_area_px
        )
        if n_adj > 0:
            touching_tiles.append(tile)
            touching_inst_total += n_adj

    touching_tiles.sort(key=lambda t: t.tile_id)
    return touching_tiles, int(touching_inst_total)


def evaluate_masks_against_gt(
    tile_ids: list[str],
    gt_by_id: dict[str, np.ndarray],
    pred_by_id: dict[str, np.ndarray],
    pf_by_id: dict[str, PreflightResult],
    sigma_ref: float,
    min_area_px: int = MIN_AREA_PX,
) -> dict[str, Any]:
    """Compute exact pixel, bleed, merge-contamination, cleanliness, and empty-FP metrics."""
    tp = fp = fn = 0
    bleed_px = 0
    pred_1l_px_total = 0

    pred_1l_inst_total = 0
    matched_1l_inst = 0
    contaminated_1l_inst = 0
    clean_areas: list[int] = []
    clean_scores: list[float] = []

    empty_total = 0
    empty_fp = 0

    for tid in tile_ids:
        gt = gt_by_id[tid]
        pr = pred_by_id[tid]
        cmap = pf_by_id[tid].contrast_map

        gt_1l = gt == 1
        gt_2p = gt >= 2
        pr_1l = pr == 1

        tp += int(np.sum(gt_1l & pr_1l))
        fp += int(np.sum((~gt_1l) & pr_1l))
        fn += int(np.sum(gt_1l & (~pr_1l)))
        bleed_px += int(np.sum(pr_1l & gt_2p))
        pred_1l_px_total += int(np.sum(pr_1l))

        n_pr_1l_tile = 0
        if np.any(pr_1l):
            n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(
                pr_1l.astype(np.uint8), connectivity=8
            )
            for lbl in range(1, n_lbl):
                area = int(stats[lbl, cv2.CC_STAT_AREA])
                if area < min_area_px:
                    continue
                n_pr_1l_tile += 1
                comp_bool = lbls == lbl
                ov_1l = int(np.sum(comp_bool & gt_1l))
                ov_2p = int(np.sum(comp_bool & gt_2p))
                if ov_1l > 0:
                    matched_1l_inst += 1
                    if ov_2p >= 50:
                        contaminated_1l_inst += 1
                    pts = cmap[comp_bool]
                    _std, cscore = compute_component_cleanliness(pts, comp_bool, sigma_ref)
                    clean_areas.append(area)
                    clean_scores.append(cscore)
        pred_1l_inst_total += n_pr_1l_tile

        if int(gt.max()) == 0:
            empty_total += 1
            if n_pr_1l_tile >= 1:
                empty_fp += 1

    iou = float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else 0.0
    dice = float((2 * tp) / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    bleed_pct = float(100.0 * bleed_px / pred_1l_px_total) if pred_1l_px_total > 0 else 0.0
    merge_contam_pct = (
        float(100.0 * contaminated_1l_inst / matched_1l_inst) if matched_1l_inst > 0 else 0.0
    )
    empty_fp_pct = float(100.0 * empty_fp / empty_total) if empty_total > 0 else 0.0

    return {
        "num_tiles": len(tile_ids),
        "iou_1L": iou,
        "dice_1L": dice,
        "precision_1L": prec,
        "recall_1L": rec,
        "tp_1L_px": int(tp),
        "fp_1L_px": int(fp),
        "fn_1L_px": int(fn),
        "bleed_px_on_gt_2p": int(bleed_px),
        "pred_1L_px_total": int(pred_1l_px_total),
        "bleed_error_rate_pct": bleed_pct,
        "pred_1L_instances": int(pred_1l_inst_total),
        "matched_1L_instances": int(matched_1l_inst),
        "contaminated_1L_instances": int(contaminated_1l_inst),
        "instance_merge_contamination_pct": merge_contam_pct,
        "mean_clean_1L_area_px": float(np.mean(clean_areas)) if clean_areas else 0.0,
        "mean_cleanliness_score": float(np.mean(clean_scores)) if clean_scores else 0.0,
        "empty_tiles_total": int(empty_total),
        "empty_tiles_with_1L_fp": int(empty_fp),
        "empty_tile_fp_rate_pct": empty_fp_pct,
    }


def tune_on_validation(
    adapter: ZenodoMaskTerialAdapter,
    val_tiles: list[ScanTile],
    profile: dict[str, Any],
    gate: OpticalPreflightGate,
) -> dict[str, Any]:
    """Select Layer 2B thresholds strictly on Real_GrapheneH/val (never touching test)."""
    print("\nTuning & validating Layer 2B thresholds on Real_GrapheneH/val (66 tiles)...")
    val_rgb: dict[str, np.ndarray] = {}
    val_gt: dict[str, np.ndarray] = {}
    val_pf: dict[str, PreflightResult] = {}
    val_pred_raw: dict[str, np.ndarray] = {}

    det = UnetFlakeDetector(UNET_CKPT_PATH, device="cuda", use_amp=True)
    try:
        # Warmup
        _ = det.predict(adapter.load_tile_image(val_tiles[0]))
        for tile in tqdm(val_tiles, desc="Val cache + U-Net raw", leave=False):
            rgb = adapter.load_tile_image(tile)
            gt = adapter.load_tile_mask(tile)
            assert gt is not None
            val_rgb[tile.tile_id] = rgb
            val_gt[tile.tile_id] = gt
            val_pf[tile.tile_id] = gate.run(rgb)
            val_pred_raw[tile.tile_id] = det.predict(rgb).semantic_mask
    finally:
        det.close()
        del det
        gc.collect()
        torch.cuda.empty_cache()

    val_ids = [t.tile_id for t in val_tiles]
    sigma_ref = float(profile["sigma_ref"])
    base_m = evaluate_masks_against_gt(val_ids, val_gt, val_pred_raw, val_pf, sigma_ref)
    print(
        f"  Val BASE (OFF): 1L Dice={base_m['dice_1L']:.4f} (P={base_m['precision_1L']:.3f}, "
        f"R={base_m['recall_1L']:.3f}) | bleed={base_m['bleed_error_rate_pct']:.2f}% | "
        f"emptyFP={base_m['empty_tile_fp_rate_pct']:.1f}%"
    )

    grid_results = []
    best_cfg = None
    best_obj = -1e9
    for mh_max in (2.5, 3.0, 3.5):
        for s_std in (0.04, 0.05):
            dec = SubFlakeTerraceDecomposer(
                profile,
                mahalanobis_max=mh_max,
                split_std_thresh=s_std,
                preflight_gate=gate,
            )
            refined_map = {}
            splits = rej = specks = 0
            for tid in val_ids:
                out = dec.decompose(val_rgb[tid], val_pred_raw[tid], preflight_result=val_pf[tid])
                refined_map[tid] = out.refined_mask
                splits += out.n_terrace_splits
                rej += out.n_contrast_rejected
                specks += out.n_specks_removed
            m = evaluate_masks_against_gt(val_ids, val_gt, refined_map, val_pf, sigma_ref)
            rec_drop = base_m["recall_1L"] - m["recall_1L"]
            # Prefer higher 1L Dice + lower bleed while ensuring recall drop < 5%
            obj = (m["dice_1L"] - 0.005 * m["bleed_error_rate_pct"]) if rec_drop < 0.05 else -1.0
            row = {
                "mahalanobis_max": mh_max,
                "split_std_thresh": s_std,
                "dice_1L": m["dice_1L"],
                "iou_1L": m["iou_1L"],
                "precision_1L": m["precision_1L"],
                "recall_1L": m["recall_1L"],
                "recall_drop": float(rec_drop),
                "bleed_error_rate_pct": m["bleed_error_rate_pct"],
                "empty_tile_fp_rate_pct": m["empty_tile_fp_rate_pct"],
                "n_splits": splits,
                "n_rejected": rej,
                "n_specks": specks,
                "objective": float(obj),
            }
            grid_results.append(row)
            print(
                f"  mh={mh_max:.1f}, std={s_std:.2f} -> Dice={m['dice_1L']:.4f} "
                f"(P={m['precision_1L']:.3f}, R={m['recall_1L']:.3f}, dR={-rec_drop:+.3f}) | "
                f"bleed={m['bleed_error_rate_pct']:.2f}% | splits={splits}, rej={rej}"
            )
            if obj > best_obj:
                best_obj = obj
                best_cfg = row

    assert best_cfg is not None
    print(
        f"  -> Selected on val: mahalanobis_max={best_cfg['mahalanobis_max']}, "
        f"split_std_thresh={best_cfg['split_std_thresh']}"
    )
    return {"val_baseline": base_m, "grid": grid_results, "selected": best_cfg}


def overlay_mask_on_rgb(rgb_u8: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    base = rgb_u8.astype(np.float32)
    out = base.copy()
    for cid in (1, 2, 3, 4):
        region = mask == cid
        if not np.any(region):
            continue
        color = np.array(CLASS_COLORS_RGB[cid], dtype=np.float32)
        out[region] = (1.0 - alpha) * base[region] + alpha * color
        contours, _ = cv2.findContours(
            region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        if contours:
            out_u8 = np.clip(out, 0, 255).astype(np.uint8)
            cv2.drawContours(out_u8, contours, -1, tuple(int(c) for c in color), thickness=2)
            out = out_u8.astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def _crop_box_for_change(gt: np.ndarray, raw: np.ndarray, ref: np.ndarray, min_side: int = 256) -> tuple[int, int, int, int]:
    h, w = gt.shape
    changed = (raw == 1) != (ref == 1)
    if np.any(changed & (gt >= 1)):
        ys, xs = np.nonzero(changed & (gt >= 1))
    elif np.any(changed):
        ys, xs = np.nonzero(changed)
    elif np.any(gt == 1):
        ys, xs = np.nonzero(gt == 1)
    else:
        ys, xs = np.array([h // 2]), np.array([w // 2])
    cx = float(np.median(xs))
    cy = float(np.median(ys))
    bw = int(np.max(xs) - np.min(xs)) + 1
    bh = int(np.max(ys) - np.min(ys)) + 1
    side = max(min_side, int(round(1.9 * max(bw, bh))))
    side = min(side, h, w)
    x0 = int(round(cx - side / 2.0))
    y0 = int(round(cy - side / 2.0))
    x0 = max(0, min(x0, w - side))
    y0 = max(0, min(y0, h - side))
    return y0, y0 + side, x0, x0 + side


def _tile_iou_bleed(gt: np.ndarray, pr: np.ndarray) -> tuple[float, float]:
    g1 = gt == 1
    p1 = pr == 1
    inter = int(np.sum(g1 & p1))
    union = int(np.sum(g1 | p1))
    iou = float(inter / union) if union > 0 else 1.0
    p1_n = int(np.sum(p1))
    bleed = float(100.0 * np.sum(p1 & (gt >= 2)) / p1_n) if p1_n > 0 else 0.0
    return iou, bleed


def save_fig06(
    examples: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Save FIG-06: 4 representative tiles x 4 columns (RGB | GT | OFF | ON)."""
    n_rows = len(examples)
    fig, axes = plt.subplots(n_rows, 4, figsize=(15.5, 3.85 * n_rows), dpi=150)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r_idx, ex in enumerate(examples):
        rgb = ex["rgb"]
        gt = ex["gt"]
        raw = ex["raw"]
        ref = ex["ref"]
        y0, y1, x0, x1 = _crop_box_for_change(gt, raw, ref, min_side=256)

        rgb_c = rgb[y0:y1, x0:x1]
        gt_c = overlay_mask_on_rgb(rgb_c, gt[y0:y1, x0:x1], alpha=0.45)
        raw_c = overlay_mask_on_rgb(rgb_c, raw[y0:y1, x0:x1], alpha=0.45)
        ref_c = overlay_mask_on_rgb(rgb_c, ref[y0:y1, x0:x1], alpha=0.45)

        iou_off, bleed_off = _tile_iou_bleed(gt, raw)
        iou_on, bleed_on = _tile_iou_bleed(gt, ref)

        titles = [
            f"{ex['detector']} | {ex['tile_id'][:8]}..\nRaw RGB Crop ({x1 - x0}x{y1 - y0})",
            "Ground-Truth Overlay\n(cyan=1L, yellow=2L, orange=3L, red=4L)",
            f"Layer 2B OFF (Raw)\n1L IoU={iou_off:.3f} | bleed={bleed_off:.1f}%",
            f"Layer 2B ON (Refined)\n1L IoU={iou_on:.3f} | bleed={bleed_on:.1f}% | sp={ex['splits']} rj={ex['rejected']}",
        ]
        for c_idx, (img, title) in enumerate(zip((rgb_c, gt_c, raw_c, ref_c), titles)):
            ax = axes[r_idx, c_idx]
            ax.imshow(img)
            ax.set_title(title, fontsize=8.8, pad=5)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#444444")
                spine.set_linewidth(0.8)

    legend_handles = [
        mpatches.Patch(
            facecolor=np.array(CLASS_COLORS_RGB[cid]) / 255.0,
            edgecolor="black",
            linewidth=0.6,
            label=f"{cid}: {CLASS_NAMES[cid]}",
        )
        for cid in (1, 2, 3, 4)
    ]
    fig.suptitle(
        "FIG-06 — Layer 2B Sub-Flake Terrace & Cleanliness Decomposition (OFF vs. ON)",
        fontsize=13.5,
        fontweight="bold",
        y=0.988,
    )
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=4,
        frameon=True,
        facecolor="#F8F9FA",
        edgecolor="#CCCCCC",
        fontsize=10,
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.912, bottom=0.018, wspace=0.05, hspace=0.26)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _pick_visual_examples(
    det_name: str,
    candidate_ids: list[str],
    rgb_by_id: dict[str, np.ndarray],
    gt_by_id: dict[str, np.ndarray],
    raw_by_id: dict[str, np.ndarray],
    ref_by_id: dict[str, np.ndarray],
    stats_by_id: dict[str, dict[str, int]],
    k: int = 2,
) -> list[dict[str, Any]]:
    """Deterministically pick top-k informative examples showing bleed reduction or split."""
    scored = []
    for tid in sorted(candidate_ids):
        st = stats_by_id[tid]
        iou_off, b_off = _tile_iou_bleed(gt_by_id[tid], raw_by_id[tid])
        iou_on, b_on = _tile_iou_bleed(gt_by_id[tid], ref_by_id[tid])
        bleed_gain = b_off - b_on
        iou_gain = iou_on - iou_off
        score = (
            10.0 * st["splits"]
            + 2.0 * max(bleed_gain, 0.0)
            + 40.0 * max(iou_gain, 0.0)
            + 1.0 * st["rejected"]
        )
        scored.append((score, tid))
    scored.sort(key=lambda x: (-x[0], x[1]))

    picks = []
    for _sc, tid in scored[:k]:
        picks.append(
            {
                "detector": det_name,
                "tile_id": tid,
                "rgb": rgb_by_id[tid],
                "gt": gt_by_id[tid],
                "raw": raw_by_id[tid],
                "ref": ref_by_id[tid],
                "splits": stats_by_id[tid]["splits"],
                "rejected": stats_by_id[tid]["rejected"],
            }
        )
    return picks


def _build_detector(det_name: str) -> BaseDetector:
    if det_name == "Unet-GPU-AMP":
        return UnetFlakeDetector(UNET_CKPT_PATH, device="cuda", use_amp=True)
    if det_name == "MaskTerial":
        return MaskTerialDetector(device="cuda")
    raise ValueError(f"Unknown detector: {det_name}")


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    PROFILE_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    adapter = ZenodoMaskTerialAdapter()
    gate = OpticalPreflightGate()

    # 1. Calibrate 1L optical contrast profile strictly on 372 Real_GrapheneH/train tiles
    split_data = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    train_ids = set(split_data["train_tile_ids"])
    val_ids = set(split_data["val_tile_ids"])
    scan_tr = adapter.load_scan("Real_GrapheneH", subset="train")
    train_tiles = sorted([t for t in scan_tr.tiles if t.tile_id in train_ids], key=lambda t: t.tile_id)
    val_tiles = sorted([t for t in scan_tr.tiles if t.tile_id in val_ids], key=lambda t: t.tile_id)

    if not PROFILE_PATH.is_file():
        print(f"Fitting 1L contrast profile on {len(train_tiles)} Real_GrapheneH/train tiles...")
        cal = TerraceCalibrator.fit(adapter, train_tiles, seed=SEED)
        cal.save(PROFILE_PATH)
        profile = cal.profile
        print(f"Saved profile -> {PROFILE_PATH}")
    else:
        profile = TerraceCalibrator.load(PROFILE_PATH)
        print(f"Loaded cached terrace profile: {PROFILE_PATH}")

    print(
        f"Profile 1L RGB mean={np.round(profile['mean_rgb'], 4).tolist()} | "
        f"2L RGB mean={np.round(profile['mean_2L_rgb'], 4).tolist()} | "
        f"step L2={profile['expected_terrace_step_l2']:.4f} | "
        f"sigma_ref={profile['sigma_ref']:.4f}"
    )

    # 2. Tune/validate thresholds strictly on Real_GrapheneH/val (66 tiles)
    val_tuning = tune_on_validation(adapter, val_tiles, profile, gate)
    sel_mh = float(val_tuning["selected"]["mahalanobis_max"])
    sel_std = float(val_tuning["selected"]["split_std_thresh"])
    profile["mahalanobis_threshold"] = sel_mh
    profile["split_std_thresh"] = sel_std
    PROFILE_PATH.write_text(json.dumps(profile, indent=2), encoding="utf-8")

    decomposer = SubFlakeTerraceDecomposer(
        profile,
        mahalanobis_max=sel_mh,
        split_std_thresh=sel_std,
        preflight_gate=gate,
    )

    # 3. Build Touching-1L & Stratified-100 test subsets on Real_GrapheneH/test
    scan_te = adapter.load_scan("Real_GrapheneH", subset="test")
    touching_tiles, n_touching_inst = find_touching_1L_tiles(adapter, scan_te.tiles)
    touching_ids = [t.tile_id for t in touching_tiles]

    manifests = json.loads(MANIFESTS_JSON.read_text(encoding="utf-8"))
    strat100_ids = list(manifests["manifests"]["Real_GrapheneH_test_onnx100"]["tile_ids"])
    te_by_id = {t.tile_id: t for t in scan_te.tiles}
    union_ids = sorted(set(touching_ids) | set(strat100_ids))

    print(
        f"\nTest Subsets: touching_1L={len(touching_ids)} tiles ({n_touching_inst} touching GT 1L inst) | "
        f"stratified_100={len(strat100_ids)} tiles | union={len(union_ids)} unique tiles"
    )

    # 4. Precompute Layer 1 preflight results once per unique test tile
    rgb_by_id: dict[str, np.ndarray] = {}
    gt_by_id: dict[str, np.ndarray] = {}
    pf_by_id: dict[str, PreflightResult] = {}
    for tid in tqdm(union_ids, desc="Layer 1 preflight (test union)"):
        tile = te_by_id[tid]
        rgb = adapter.load_tile_image(tile)
        gt = adapter.load_tile_mask(tile)
        assert gt is not None
        rgb_by_id[tid] = rgb
        gt_by_id[tid] = gt
        pf_by_id[tid] = gate.run(rgb)

    # 5. Sequential OFF vs ON ablation for Unet-GPU-AMP and MaskTerial
    ablation_results: dict[str, Any] = {}
    fig_examples: list[dict[str, Any]] = []
    sigma_ref = float(profile["sigma_ref"])

    for det_name in ("Unet-GPU-AMP", "MaskTerial"):
        print(f"\n=== Running Layer 2B ablation for: {det_name} ===")
        det = _build_detector(det_name)
        raw_by_id: dict[str, np.ndarray] = {}
        ref_by_id: dict[str, np.ndarray] = {}
        stats_by_id: dict[str, dict[str, int]] = {}
        l2b_latencies: list[float] = []
        tot_specks = tot_splits = tot_rej = 0

        try:
            # 1 untimed warmup
            _ = det.predict(rgb_by_id[union_ids[0]])
            for tid in tqdm(union_ids, desc=f"{det_name} + Layer 2B"):
                raw_res = det.predict(rgb_by_id[tid])
                dec_res = decomposer.decompose(
                    rgb_by_id[tid],
                    raw_res.semantic_mask,
                    preflight_result=pf_by_id[tid],
                )
                raw_by_id[tid] = raw_res.semantic_mask
                ref_by_id[tid] = dec_res.refined_mask
                stats_by_id[tid] = {
                    "specks": dec_res.n_specks_removed,
                    "splits": dec_res.n_terrace_splits,
                    "rejected": dec_res.n_contrast_rejected,
                }
                l2b_latencies.append(dec_res.latency_ms)
                tot_specks += dec_res.n_specks_removed
                tot_splits += dec_res.n_terrace_splits
                tot_rej += dec_res.n_contrast_rejected
        finally:
            det.close()
            del det
            gc.collect()
            torch.cuda.empty_cache()

        lat_arr = np.asarray(l2b_latencies, dtype=np.float64)
        det_entry: dict[str, Any] = {
            "layer2b_overhead_ms": {
                "mean": float(np.mean(lat_arr)),
                "median": float(np.median(lat_arr)),
                "p95": float(np.percentile(lat_arr, 95.0)),
            },
            "union_actions": {
                "n_specks_removed": int(tot_specks),
                "n_terrace_splits": int(tot_splits),
                "n_contrast_rejected": int(tot_rej),
            },
            "subsets": {},
        }
        for sub_name, sub_ids in [("touching_1L", touching_ids), ("stratified_100", strat100_ids)]:
            m_off = evaluate_masks_against_gt(sub_ids, gt_by_id, raw_by_id, pf_by_id, sigma_ref)
            m_on = evaluate_masks_against_gt(sub_ids, gt_by_id, ref_by_id, pf_by_id, sigma_ref)
            sub_actions = {
                "n_specks_removed": int(sum(stats_by_id[t]["specks"] for t in sub_ids)),
                "n_terrace_splits": int(sum(stats_by_id[t]["splits"] for t in sub_ids)),
                "n_contrast_rejected": int(sum(stats_by_id[t]["rejected"] for t in sub_ids)),
            }
            det_entry["subsets"][sub_name] = {
                "OFF": m_off,
                "ON": m_on,
                "actions": sub_actions,
            }
        ablation_results[det_name] = det_entry

        # Pick 2 visual examples per detector (prefer touching_1L tiles)
        fig_examples.extend(
            _pick_visual_examples(
                det_name, touching_ids, rgb_by_id, gt_by_id, raw_by_id, ref_by_id, stats_by_id, k=2
            )
        )

    # 6. Save JSON & FIG-06
    payload = {
        "seed": SEED,
        "profile_path": str(PROFILE_PATH.relative_to(REPO_ROOT)),
        "selected_thresholds": {
            "mahalanobis_max": sel_mh,
            "split_std_thresh": sel_std,
            "min_terrace_step": float(decomposer.min_terrace_step),
            "min_rg_contrast": float(decomposer.min_rg_contrast),
            "min_area_px": MIN_AREA_PX,
        },
        "validation_tuning": val_tuning,
        "test_subsets": {
            "touching_1L_tiles": len(touching_ids),
            "touching_1L_gt_instances": int(n_touching_inst),
            "stratified_100_tiles": len(strat100_ids),
            "union_tiles": len(union_ids),
        },
        "results": ablation_results,
        "saved_figure": str(OUT_FIG.relative_to(REPO_ROOT)),
        "figure_examples": [
            {"detector": e["detector"], "tile_id": e["tile_id"], "splits": e["splits"], "rejected": e["rejected"]}
            for e in fig_examples
        ],
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    save_fig06(fig_examples, OUT_FIG)

    # 7. Print clean aligned Markdown ablation table
    print(
        "\n### Layer 2B Sub-Flake Terrace & Cleanliness Ablation (`OFF` vs. `ON`, `Real_GrapheneH/test`)"
    )
    print(
        "| Detector | Subset | Mode | `1L` IoU | `1L` Dice | P / R | Bleed% | Merge Contam% | "
        "Clean 1L Area (px) | Cleanliness | Empty FP% | Splits/Rej/Spk | L2B ms |"
    )
    print("| :--- | :--- | :---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |")
    for det_name in ("MaskTerial", "Unet-GPU-AMP"):
        ov_ms = ablation_results[det_name]["layer2b_overhead_ms"]["mean"]
        for sub_name, sub_label in [
            ("touching_1L", f"Touching ({len(touching_ids)})"),
            ("stratified_100", "Strat-100"),
        ]:
            sub = ablation_results[det_name]["subsets"][sub_name]
            act = sub["actions"]
            act_s = f"{act['n_terrace_splits']}/{act['n_contrast_rejected']}/{act['n_specks_removed']}"
            for mode in ("OFF", "ON"):
                m = sub[mode]
                ms_s = f"{ov_ms:.1f}" if mode == "ON" else "0.0"
                a_s = act_s if mode == "ON" else "-"
                emp_s = f"{m['empty_tile_fp_rate_pct']:.1f}%" if m["empty_tiles_total"] > 0 else "N/A"
                print(
                    f"| `{det_name}` | {sub_label} | {mode} | {m['iou_1L']:.4f} | {m['dice_1L']:.4f} | "
                    f"{m['precision_1L']:.3f}/{m['recall_1L']:.3f} | {m['bleed_error_rate_pct']:.2f}% | "
                    f"{m['instance_merge_contamination_pct']:.1f}% | {m['mean_clean_1L_area_px']:.0f} | "
                    f"{m['mean_cleanliness_score']:.3f} | {emp_s} | {a_s} | {ms_s} |"
                )

    print(f"\nSaved Profile : {PROFILE_PATH}")
    print(f"Saved JSON    : {OUT_JSON}")
    print(f"Saved Figure  : {OUT_FIG}")


if __name__ == "__main__":
    main()
