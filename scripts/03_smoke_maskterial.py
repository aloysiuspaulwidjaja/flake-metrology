"""GPU smoke test for pretrained MaskTerial (M2F + AMM + L2) on Real_GrapheneH test tiles.

Verified MaskTerial contract:
    - Input format : BGR uint8 numpy array (H, W, 3)
      (config.yaml: INPUT.FORMAT = BGR; CLS_AMM_GrapheneH meta_data.json: BGR contrast stats)
    - Output format: list[Flake], where flake.thickness is string "1".."4" (0=BG discarded)
      mapped explicitly via THICKNESS_TO_CLASS_ID to {1: 1L, 2: 2L, 3: 3L, 4: 4L}.

Outputs:
    - Terminal ASCII summary table
    - results/benchmarks/maskterial_smoke.json
    - results/benchmarks/maskterial_smoke_grid.png (150 DPI, 5 rows x 3 columns)
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
from maskterial import MaskTerial, load_models
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.adapters import ZenodoMaskTerialAdapter

SEED = 42
NUM_TEST_TILES = 5
SPLIT = "Real_GrapheneH"
SUBSET = "test"
VRAM_LIMIT_MB = 6000.0

SEG_ROOT = REPO_ROOT / "weights" / "maskterial" / "SEG_M2F_GrapheneH"
CLS_ROOT = REPO_ROOT / "weights" / "maskterial" / "CLS_AMM_GrapheneH"
PP_ROOT = REPO_ROOT / "weights" / "maskterial" / "PP_L2_material_agnostic"

OUT_DIR = REPO_ROOT / "results" / "benchmarks"
OUT_JSON = OUT_DIR / "maskterial_smoke.json"
OUT_FIG = OUT_DIR / "maskterial_smoke_grid.png"

# Explicit MaskTerial thickness label -> semantic mask pixel ID mapping
THICKNESS_TO_CLASS_ID: dict[str, int] = {
    "1": 1,
    "2": 2,
    "3": 3,
    "4": 4,
}

# Consistent high-contrast RGB palette across EDA and benchmarks
CLASS_COLORS_RGB: dict[int, tuple[int, int, int]] = {
    1: (0, 229, 255),   # 1-Layer: cyan
    2: (255, 214, 0),   # 2-Layer: yellow
    3: (255, 109, 0),   # 3-Layer: orange
    4: (255, 23, 68),   # 4-Layer: red-pink
}
CLASS_NAMES: dict[int, str] = {
    1: "1-Layer",
    2: "2-Layer",
    3: "3-Layer",
    4: "4-Layer",
}


def overlay_mask_on_rgb(rgb_u8: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend semi-transparent class-colored mask and crisp 2px contours onto RGB image."""
    base = rgb_u8.astype(np.float32)
    out = base.copy()
    for cid in sorted(CLASS_COLORS_RGB.keys()):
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
            cv2.drawContours(
                out_u8, contours, -1, tuple(int(c) for c in color), thickness=2
            )
            out = out_u8.astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def count_gt_instances(gt_mask: np.ndarray) -> dict[str, int]:
    """Count 8-connected components per layer class (1L-4L) in ground-truth semantic mask."""
    counts: dict[str, int] = {}
    for cid in (1, 2, 3, 4):
        binary = (gt_mask == cid).astype(np.uint8)
        if np.any(binary):
            n_labels, _ = cv2.connectedComponents(binary, connectivity=8)
            counts[f"{cid}L"] = int(n_labels - 1)
        else:
            counts[f"{cid}L"] = 0
    return counts


def compute_binary_iou_dice(gt_bin: np.ndarray, pred_bin: np.ndarray) -> tuple[float, float, int, int, int]:
    """Compute binary IoU, Dice, intersection, union, and pixel sum counts."""
    inter = int(np.sum(gt_bin & pred_bin))
    gt_sum = int(np.sum(gt_bin))
    pred_sum = int(np.sum(pred_bin))
    union = gt_sum + pred_sum - inter
    iou = (inter / union) if union > 0 else 1.0
    denom = gt_sum + pred_sum
    dice = (2.0 * inter / denom) if denom > 0 else 1.0
    return float(iou), float(dice), inter, union, gt_sum + pred_sum


def _fmt_counts(c: dict[str, int]) -> str:
    return "/".join(str(c[f"{cid}L"]) for cid in (1, 2, 3, 4))


def main() -> None:
    np.random.seed(SEED)
    random.seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for MaskTerial GPU smoke test, but torch.cuda.is_available() is False.")

    device_name = torch.cuda.get_device_name(0)
    print(f"CUDA device: {device_name} (torch {torch.__version__})")

    # 1. Load Real_GrapheneH test tiles via Layer 0 adapter
    adapter = ZenodoMaskTerialAdapter()
    scan = adapter.load_scan(SPLIT, subset=SUBSET)
    mono_tiles = []
    for tile in tqdm(scan.tiles, desc="Selecting 1L test tiles", leave=False):
        mask = adapter.load_tile_mask(tile)
        if mask is not None and np.any(mask == 1):
            mono_tiles.append(tile)

    mono_tiles.sort(key=lambda t: t.tile_id)
    if len(mono_tiles) < NUM_TEST_TILES + 1:
        raise RuntimeError(
            f"Need at least {NUM_TEST_TILES + 1} 1-Layer test tiles in {SPLIT}, found {len(mono_tiles)}."
        )

    rng = random.Random(SEED)
    sampled_tiles = sorted(rng.sample(mono_tiles, NUM_TEST_TILES), key=lambda t: t.tile_id)
    sampled_ids = {t.tile_id for t in sampled_tiles}
    warmup_tile = next(t for t in mono_tiles if t.tile_id not in sampled_ids)

    # 2. Load MaskTerial on CUDA
    print("Loading MaskTerial (M2F + AMM + L2) on CUDA...")
    t_load0 = time.perf_counter()
    seg_model, cls_model, pp_model = load_models(
        seg_model_type="M2F",
        seg_model_root=str(SEG_ROOT),
        cls_model_type="AMM",
        cls_model_root=str(CLS_ROOT),
        pp_model_type="L2",
        pp_model_root=str(PP_ROOT),
        device="cuda",
    )
    model = MaskTerial(
        segmentation_model=seg_model,
        classification_model=cls_model,
        postprocessing_model=pp_model,
        device="cuda",
    )
    torch.cuda.synchronize()
    load_time_s = float(time.perf_counter() - t_load0)
    vram_after_load_mb = float(torch.cuda.memory_allocated() / (1024.0 ** 2))
    print(f"Loaded in {load_time_s:.2f}s | allocated VRAM after load: {vram_after_load_mb:.1f} MB")

    # 3. Untimed warmup tile
    print(f"Warming up on tile {warmup_tile.tile_id[:12]}... (untimed)")
    warmup_rgb = adapter.load_tile_image(warmup_tile)
    warmup_bgr = cv2.cvtColor(warmup_rgb, cv2.COLOR_RGB2BGR)
    with torch.inference_mode():
        _ = model.predict(warmup_bgr)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # 4. Timed inference on 5 sampled tiles
    tile_records: list[dict[str, Any]] = []
    vis_rows: list[dict[str, Any]] = []
    unexpected_labels: list[str] = []

    pooled_inter = 0
    pooled_union = 0
    pooled_denom = 0
    latencies_ms: list[float] = []
    ious_1l: list[float] = []
    dices_1l: list[float] = []

    for tile in tqdm(sampled_tiles, desc="MaskTerial GPU inference"):
        rgb_u8 = adapter.load_tile_image(tile)
        gt_mask = adapter.load_tile_mask(tile)
        assert gt_mask is not None
        h, w = gt_mask.shape

        # Strictly convert RGB -> BGR uint8 for MaskTerial contract
        bgr_u8 = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)

        with torch.inference_mode():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            flakes = model.predict(bgr_u8)
            torch.cuda.synchronize()
            latency_ms = float((time.perf_counter() - t0) * 1000.0)

        # Rasterize predicted semantic mask sorted by ascending confidence
        # so higher-confidence detections win overlapping pixels.
        mapped_flakes = []
        pred_counts = {f"{cid}L": 0 for cid in (1, 2, 3, 4)}
        raw_labels_seen = []
        for fl in flakes:
            raw_lbl = str(fl.thickness).strip()
            raw_labels_seen.append(raw_lbl)
            cid = THICKNESS_TO_CLASS_ID.get(raw_lbl)
            if cid is None:
                unexpected_labels.append(raw_lbl)
                continue
            conf = float(1.0 - float(fl.false_positive_probability))
            pred_counts[f"{cid}L"] += 1
            mapped_flakes.append((conf, cid, fl))

        mapped_flakes.sort(key=lambda item: item[0])
        pred_sem = np.zeros((h, w), dtype=np.uint8)
        for _conf, cid, fl in mapped_flakes:
            fl_mask = fl.mask
            if isinstance(fl_mask, torch.Tensor):
                fl_mask = fl_mask.cpu().numpy()
            pred_sem[fl_mask.astype(bool)] = np.uint8(cid)

        gt_counts = count_gt_instances(gt_mask)
        gt_1l = gt_mask == 1
        pred_1l = pred_sem == 1
        iou_1l, dice_1l, inter, union, denom = compute_binary_iou_dice(gt_1l, pred_1l)

        latencies_ms.append(latency_ms)
        ious_1l.append(iou_1l)
        dices_1l.append(dice_1l)
        pooled_inter += inter
        pooled_union += union
        pooled_denom += denom

        rec = {
            "tile_id": tile.tile_id,
            "image_path": str(tile.image_path.relative_to(REPO_ROOT)),
            "mask_path": str(tile.mask_path.relative_to(REPO_ROOT)) if tile.mask_path else None,
            "set_name": tile.metadata.get("set_name"),
            "latency_ms": round(latency_ms, 2),
            "gt_1L_pixels": int(gt_1l.sum()),
            "pred_1L_pixels": int(pred_1l.sum()),
            "iou_1L": float(iou_1l),
            "dice_1L": float(dice_1l),
            "gt_instance_counts": gt_counts,
            "pred_instance_counts": pred_counts,
            "raw_thickness_labels": raw_labels_seen,
            "num_detections_total": len(mapped_flakes),
            "num_gt_total": int(sum(gt_counts.values())),
        }
        tile_records.append(rec)
        vis_rows.append(
            {
                "tile_id": tile.tile_id,
                "rgb_u8": rgb_u8,
                "gt_mask": gt_mask,
                "pred_mask": pred_sem,
                "latency_ms": latency_ms,
                "iou_1l": iou_1l,
                "dice_1l": dice_1l,
                "gt_counts": gt_counts,
                "pred_counts": pred_counts,
            }
        )

    peak_vram_alloc_mb = float(torch.cuda.max_memory_allocated() / (1024.0 ** 2))
    peak_vram_resv_mb = float(torch.cuda.max_memory_reserved() / (1024.0 ** 2))
    vram_safe = bool(peak_vram_alloc_mb < VRAM_LIMIT_MB)

    pooled_iou_1l = float(pooled_inter / pooled_union) if pooled_union > 0 else 1.0
    pooled_dice_1l = float(2.0 * pooled_inter / pooled_denom) if pooled_denom > 0 else 1.0

    # 5. Render 5x3 visual verification grid (150 DPI)
    fig, axes = plt.subplots(NUM_TEST_TILES, 3, figsize=(15, 16.5), dpi=150)
    for row_idx, item in enumerate(vis_rows):
        rgb = item["rgb_u8"]
        gt_ov = overlay_mask_on_rgb(rgb, item["gt_mask"], alpha=0.45)
        pred_ov = overlay_mask_on_rgb(rgb, item["pred_mask"], alpha=0.45)

        titles = [
            f"Raw RGB | {item['tile_id'][:10]}..",
            f"GT Mask | 1L/2L/3L/4L = {_fmt_counts(item['gt_counts'])}",
            (
                f"MaskTerial Pred | {item['latency_ms']:.1f} ms | "
                f"1L IoU={item['iou_1l']:.3f}, Dice={item['dice_1l']:.3f}\n"
                f"1L/2L/3L/4L = {_fmt_counts(item['pred_counts'])}"
            ),
        ]
        for col_idx, (img, title) in enumerate(zip((rgb, gt_ov, pred_ov), titles)):
            ax = axes[row_idx, col_idx]
            ax.imshow(img)
            ax.set_title(title, fontsize=9.2, pad=5)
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
        (
            f"MaskTerial GPU Smoke Test — {SPLIT}/{SUBSET} ({device_name})\n"
            f"Mean Latency: {np.mean(latencies_ms):.1f} ms/tile | "
            f"Peak VRAM: {peak_vram_alloc_mb:.0f} MB | "
            f"Mean 1L IoU: {np.mean(ious_1l):.3f} | Pooled 1L IoU: {pooled_iou_1l:.3f}"
        ),
        fontsize=12.5,
        fontweight="bold",
        y=0.988,
    )
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.946),
        ncol=4,
        frameon=True,
        facecolor="#F8F9FA",
        edgecolor="#CCCCCC",
        fontsize=10,
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.905, bottom=0.015, wspace=0.04, hspace=0.22)
    fig.savefig(OUT_FIG, dpi=150)
    plt.close(fig)

    # 6. Save JSON summary (native Python types)
    payload: dict[str, Any] = {
        "seed": SEED,
        "split": SPLIT,
        "subset": SUBSET,
        "warmup_tile_id": warmup_tile.tile_id,
        "model_contract": {
            "seg_weights": str(SEG_ROOT.relative_to(REPO_ROOT)),
            "cls_weights": str(CLS_ROOT.relative_to(REPO_ROOT)),
            "pp_weights": str(PP_ROOT.relative_to(REPO_ROOT)),
            "input_color_format": "BGR",
            "input_dtype": "uint8",
            "thickness_to_class_id": THICKNESS_TO_CLASS_ID,
            "score_threshold": float(model.score_threshold),
            "min_class_occupancy": float(model.min_class_occupancy),
            "size_threshold": int(model.size_threshold),
            "unexpected_labels_encountered": sorted(set(unexpected_labels)),
        },
        "hardware": {
            "device_name": device_name,
            "torch_version": str(torch.__version__),
            "cuda_version": str(torch.version.cuda),
            "model_load_time_s": round(load_time_s, 3),
            "vram_after_load_mb": round(vram_after_load_mb, 2),
            "peak_vram_allocated_mb": round(peak_vram_alloc_mb, 2),
            "peak_vram_reserved_mb": round(peak_vram_resv_mb, 2),
            "vram_limit_mb": VRAM_LIMIT_MB,
            "vram_under_6000mb": vram_safe,
        },
        "summary": {
            "num_tiles": NUM_TEST_TILES,
            "latency_ms_mean": float(np.mean(latencies_ms)),
            "latency_ms_std": float(np.std(latencies_ms)),
            "latency_ms_median": float(np.median(latencies_ms)),
            "latency_ms_min": float(np.min(latencies_ms)),
            "latency_ms_max": float(np.max(latencies_ms)),
            "mean_iou_1L": float(np.mean(ious_1l)),
            "mean_dice_1L": float(np.mean(dices_1l)),
            "pooled_iou_1L": pooled_iou_1l,
            "pooled_dice_1L": pooled_dice_1l,
            "total_gt_instances": {
                f"{cid}L": int(sum(r["gt_instance_counts"][f"{cid}L"] for r in tile_records))
                for cid in (1, 2, 3, 4)
            },
            "total_pred_instances": {
                f"{cid}L": int(sum(r["pred_instance_counts"][f"{cid}L"] for r in tile_records))
                for cid in (1, 2, 3, 4)
            },
        },
        "per_tile": tile_records,
        "saved_figure": str(OUT_FIG.relative_to(REPO_ROOT)),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # 7. Print concise summary table
    sep = "=" * 98
    subsep = "-" * 98
    print(f"\n{sep}")
    print(f"MASKTERIAL GPU SMOKE TEST — {SPLIT}/{SUBSET} ({device_name})")
    print(sep)
    print(
        f"{'Tile ID':<14} {'Latency ms':>11} {'1L IoU':>8} {'1L Dice':>8} "
        f"{'GT 1/2/3/4':>13} {'Pred 1/2/3/4':>13} {'GT 1Lpx':>9} {'Pred 1Lpx':>10}"
    )
    print(subsep)
    for r in tile_records:
        print(
            f"{r['tile_id'][:12]:<14} {r['latency_ms']:>11.1f} {r['iou_1L']:>8.3f} {r['dice_1L']:>8.3f} "
            f"{_fmt_counts(r['gt_instance_counts']):>13} {_fmt_counts(r['pred_instance_counts']):>13} "
            f"{r['gt_1L_pixels']:>9} {r['pred_1L_pixels']:>10}"
        )
    print(subsep)
    s = payload["summary"]
    print(
        f"Mean Latency : {s['latency_ms_mean']:.1f} +/- {s['latency_ms_std']:.1f} ms/tile "
        f"(median {s['latency_ms_median']:.1f}, range {s['latency_ms_min']:.1f}-{s['latency_ms_max']:.1f})"
    )
    print(
        f"1-Layer Metr : mean IoU={s['mean_iou_1L']:.3f}, mean Dice={s['mean_dice_1L']:.3f} | "
        f"pooled IoU={s['pooled_iou_1L']:.3f}, pooled Dice={s['pooled_dice_1L']:.3f}"
    )
    print(
        f"Total Inst   : GT {_fmt_counts(s['total_gt_instances'])} vs Pred {_fmt_counts(s['total_pred_instances'])} (1L/2L/3L/4L)"
    )
    print(
        f"Peak VRAM    : allocated={peak_vram_alloc_mb:.1f} MB | reserved={peak_vram_resv_mb:.1f} MB | "
        f"under 6000 MB: {'YES' if vram_safe else 'NO'}"
    )
    if unexpected_labels:
        print(f"[WARN] Unexpected labels encountered: {sorted(set(unexpected_labels))}")
    print(sep)
    print(f"Saved JSON   : {OUT_JSON}")
    print(f"Saved Figure : {OUT_FIG}")


if __name__ == "__main__":
    main()
