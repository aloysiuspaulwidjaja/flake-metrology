"""Day 4 Part B: Full leakage-free multi-split test benchmark & FIG-05 Pareto plot.

Runs all 4 unified BaseDetector implementations SEQUENTIALLY (releasing GPU VRAM
between detectors via close() + gc.collect() + torch.cuda.empty_cache()) with
incremental per-(detector, eval_key) JSON caching.

Outputs:
    - results/benchmarks/eval_manifests.json
    - results/benchmarks/cache/{detector_name}__{eval_key}.json
    - results/benchmarks/detector_benchmarks.json
    - results/benchmarks/detector_pareto_plot.png (150 DPI, FIG-05)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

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
from src.detectors import (
    BaseDetector,
    GMMFlakeDetector,
    MaskTerialDetector,
    OnnxUnetFlakeDetector,
    UnetFlakeDetector,
    semantic_mask_to_instances,
)

SEED = 42
STRATA_ORDER = ("has_1L", "has_2L_4L_only", "empty")
MIN_INSTANCE_AREA_PX = 50

DUP_AUDIT_JSON = REPO_ROOT / "results" / "eda" / "duplicate_audit.json"
BENCH_DIR = REPO_ROOT / "results" / "benchmarks"
CACHE_DIR = BENCH_DIR / "cache"
MANIFESTS_JSON = BENCH_DIR / "eval_manifests.json"
SUMMARY_JSON = BENCH_DIR / "detector_benchmarks.json"
FIG_PARETO = BENCH_DIR / "detector_pareto_plot.png"

GMM_PARAMS_PATH = REPO_ROOT / "weights" / "gmm" / "gmm_graphene_h.json"
UNET_CKPT_PATH = REPO_ROOT / "weights" / "unet" / "best.pth"
ONNX_PATH = REPO_ROOT / "weights" / "unet" / "unet_graphene.onnx"

# Strict execution order (sequential, one detector in memory at a time)
EVAL_SCHEDULE: list[tuple[str, list[str]]] = [
    ("2DMatGMM", ["Real_GrapheneH_test_all", "Real_GrapheneM_test_dedup", "Real_GrapheneL_test_dedup300"]),
    ("Unet-GPU-AMP", ["Real_GrapheneH_test_all", "Real_GrapheneM_test_dedup", "Real_GrapheneL_test_dedup300"]),
    ("Unet-ONNX-CPU", ["Real_GrapheneH_test_onnx100"]),
    ("MaskTerial", ["Real_GrapheneH_test_all", "Real_GrapheneM_test_dedup", "Real_GrapheneL_test_dedup300"]),
]


def _classify_strata(
    adapter: ZenodoMaskTerialAdapter, tiles: list[ScanTile], desc: str
) -> dict[str, list[ScanTile]]:
    strata: dict[str, list[ScanTile]] = {k: [] for k in STRATA_ORDER}
    for tile in tqdm(tiles, desc=desc, leave=False):
        mask = adapter.load_tile_mask(tile)
        if mask is None:
            raise ValueError(f"Missing GT mask for test tile: {tile.tile_id}")
        if np.any(mask == 1):
            strata["has_1L"].append(tile)
        elif np.any(mask > 0):
            strata["has_2L_4L_only"].append(tile)
        else:
            strata["empty"].append(tile)
    for k in STRATA_ORDER:
        strata[k].sort(key=lambda t: t.tile_id)
    return strata


def _stratified_sample(
    strata: dict[str, list[ScanTile]], target_n: int, seed: int = SEED
) -> list[ScanTile]:
    """Deterministic largest-remainder stratified sampling preserving stratum proportions."""
    total = sum(len(strata[k]) for k in STRATA_ORDER)
    if target_n >= total:
        out = [t for k in STRATA_ORDER for t in strata[k]]
        out.sort(key=lambda t: t.tile_id)
        return out

    exact = {k: (len(strata[k]) * target_n) / total for k in STRATA_ORDER}
    counts = {k: min(len(strata[k]), int(math.floor(exact[k]))) for k in STRATA_ORDER}
    remainder = target_n - sum(counts.values())

    # Distribute remaining quota to largest fractional remainders
    order = sorted(
        STRATA_ORDER,
        key=lambda k: (exact[k] - counts[k], len(strata[k]) - counts[k]),
        reverse=True,
    )
    for k in order:
        if remainder <= 0:
            break
        if counts[k] < len(strata[k]):
            counts[k] += 1
            remainder -= 1

    rng = random.Random(seed)
    chosen: list[ScanTile] = []
    for k in STRATA_ORDER:
        pool = list(strata[k])
        rng.shuffle(pool)
        chosen.extend(pool[: counts[k]])
    chosen.sort(key=lambda t: t.tile_id)
    return chosen


def _strata_counts(strata: dict[str, list[ScanTile]]) -> dict[str, int]:
    return {k: len(strata[k]) for k in STRATA_ORDER}


def _subset_strata_counts(
    selected: list[ScanTile], full_strata: dict[str, list[ScanTile]]
) -> dict[str, int]:
    sel_ids = {t.tile_id for t in selected}
    return {k: sum(1 for t in full_strata[k] if t.tile_id in sel_ids) for k in STRATA_ORDER}


def build_or_load_manifests(
    adapter: ZenodoMaskTerialAdapter, force: bool = False
) -> tuple[dict[str, Any], dict[str, list[ScanTile]]]:
    """Build deterministic leakage-free evaluation manifests and resolve ScanTile lists."""
    dup = json.loads(DUP_AUDIT_JSON.read_text(encoding="utf-8"))
    ebp = dup["exclude_by_directed_pair"]
    excl_h_to_m = set(ebp["Real_GrapheneH->Real_GrapheneM"]["test"])
    excl_h_to_l = set(ebp["Real_GrapheneH->Real_GrapheneL"]["test"])

    scan_h = adapter.load_scan("Real_GrapheneH", subset="test")
    scan_m = adapter.load_scan("Real_GrapheneM", subset="test", exclude_stems=excl_h_to_m)
    scan_l = adapter.load_scan("Real_GrapheneL", subset="test", exclude_stems=excl_h_to_l)

    by_split = {
        "Real_GrapheneH": {t.tile_id: t for t in scan_h.tiles},
        "Real_GrapheneM": {t.tile_id: t for t in scan_m.tiles},
        "Real_GrapheneL": {t.tile_id: t for t in scan_l.tiles},
    }

    if MANIFESTS_JSON.is_file() and not force:
        manifests = json.loads(MANIFESTS_JSON.read_text(encoding="utf-8"))
        tile_lists: dict[str, list[ScanTile]] = {}
        for key, entry in manifests["manifests"].items():
            sp = entry["split"]
            tile_lists[key] = [by_split[sp][tid] for tid in entry["tile_ids"]]
        print(f"Loaded existing evaluation manifests: {MANIFESTS_JSON}")
        return manifests, tile_lists

    print("Building deterministic leakage-free evaluation manifests (seed=42)...")
    strata_h = _classify_strata(adapter, scan_h.tiles, "Stratify H/test")
    strata_m = _classify_strata(adapter, scan_m.tiles, "Stratify M/test dedup")
    strata_l = _classify_strata(adapter, scan_l.tiles, "Stratify L/test dedup")

    h_all = sorted(scan_h.tiles, key=lambda t: t.tile_id)
    h_onnx100 = _stratified_sample(strata_h, 100, seed=SEED)
    m_dedup = sorted(scan_m.tiles, key=lambda t: t.tile_id)
    l_dedup300 = _stratified_sample(strata_l, 300, seed=SEED)

    manifests = {
        "seed": SEED,
        "duplicate_audit_source": str(DUP_AUDIT_JSON.relative_to(REPO_ROOT)),
        "exclusions_applied": {
            "Real_GrapheneH->Real_GrapheneM": {
                "total_on_disk": int(scan_m.metadata["total_images_on_disk"]),
                "excluded_count": int(scan_m.metadata["excluded_stems_applied"]),
                "remaining_count": len(m_dedup),
            },
            "Real_GrapheneH->Real_GrapheneL": {
                "total_on_disk": int(scan_l.metadata["total_images_on_disk"]),
                "excluded_count": int(scan_l.metadata["excluded_stems_applied"]),
                "remaining_count": len(scan_l.tiles),
            },
        },
        "manifests": {
            "Real_GrapheneH_test_all": {
                "split": "Real_GrapheneH",
                "subset": "test",
                "count": len(h_all),
                "strata": _strata_counts(strata_h),
                "tile_ids": [t.tile_id for t in h_all],
            },
            "Real_GrapheneH_test_onnx100": {
                "split": "Real_GrapheneH",
                "subset": "test",
                "count": len(h_onnx100),
                "strata": _subset_strata_counts(h_onnx100, strata_h),
                "tile_ids": [t.tile_id for t in h_onnx100],
            },
            "Real_GrapheneM_test_dedup": {
                "split": "Real_GrapheneM",
                "subset": "test",
                "count": len(m_dedup),
                "strata": _strata_counts(strata_m),
                "tile_ids": [t.tile_id for t in m_dedup],
            },
            "Real_GrapheneL_test_dedup300": {
                "split": "Real_GrapheneL",
                "subset": "test",
                "count": len(l_dedup300),
                "strata": _subset_strata_counts(l_dedup300, strata_l),
                "tile_ids": [t.tile_id for t in l_dedup300],
            },
        },
    }
    MANIFESTS_JSON.write_text(json.dumps(manifests, indent=2), encoding="utf-8")

    tile_lists = {
        "Real_GrapheneH_test_all": h_all,
        "Real_GrapheneH_test_onnx100": h_onnx100,
        "Real_GrapheneM_test_dedup": m_dedup,
        "Real_GrapheneL_test_dedup300": l_dedup300,
    }
    print(
        f"Manifests saved -> {MANIFESTS_JSON}\n"
        f"  H_test_all     : {len(h_all)} tiles (strata={manifests['manifests']['Real_GrapheneH_test_all']['strata']})\n"
        f"  H_test_onnx100 : {len(h_onnx100)} tiles (strata={manifests['manifests']['Real_GrapheneH_test_onnx100']['strata']})\n"
        f"  M_test_dedup   : {len(m_dedup)} tiles (excluded {scan_m.metadata['excluded_stems_applied']}/{scan_m.metadata['total_images_on_disk']}, strata={manifests['manifests']['Real_GrapheneM_test_dedup']['strata']})\n"
        f"  L_test_dedup300: {len(l_dedup300)} tiles (excluded {scan_l.metadata['excluded_stems_applied']}/{scan_l.metadata['total_images_on_disk']}, pool={len(scan_l.tiles)}, strata={manifests['manifests']['Real_GrapheneL_test_dedup300']['strata']})"
    )
    return manifests, tile_lists


def _build_detector(detector_name: str) -> BaseDetector:
    if detector_name == "2DMatGMM":
        return GMMFlakeDetector.load(GMM_PARAMS_PATH)
    if detector_name == "Unet-GPU-AMP":
        return UnetFlakeDetector(UNET_CKPT_PATH, device="cuda", use_amp=True)
    if detector_name == "Unet-ONNX-CPU":
        return OnnxUnetFlakeDetector(ONNX_PATH)
    if detector_name == "MaskTerial":
        return MaskTerialDetector(device="cuda")
    raise ValueError(f"Unknown detector: {detector_name}")


def _evaluate_split(
    det: BaseDetector,
    adapter: ZenodoMaskTerialAdapter,
    eval_key: str,
    tiles: list[ScanTile],
) -> dict[str, Any]:
    is_gpu = det.device == "cuda" and torch.cuda.is_available()
    if is_gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    tp = {cid: 0 for cid in (1, 2, 3, 4)}
    fp = {cid: 0 for cid in (1, 2, 3, 4)}
    fn = {cid: 0 for cid in (1, 2, 3, 4)}

    latencies_ms: list[float] = []
    gt_1l_instances = 0
    pred_1l_instances = 0
    empty_tiles_total = 0
    empty_tiles_with_1l_fp = 0

    for tile in tqdm(tiles, desc=f"{det.name} | {eval_key}"):
        rgb_u8 = adapter.load_tile_image(tile)
        gt_mask = adapter.load_tile_mask(tile)
        assert gt_mask is not None

        res = det.predict(rgb_u8)
        pred_mask = res.semantic_mask
        latencies_ms.append(float(res.latency_ms))

        # Exact pooled pixel-level TP/FP/FN per class (1L..4L)
        for cid in (1, 2, 3, 4):
            g = gt_mask == cid
            p = pred_mask == cid
            tp[cid] += int(np.sum(g & p))
            fp[cid] += int(np.sum((~g) & p))
            fn[cid] += int(np.sum(g & (~p)))

        # Instance-level 1L summary (min_area_px=50 speck filter on both GT and pred)
        gt_inst_1l = sum(
            1
            for inst in semantic_mask_to_instances(gt_mask, min_area_px=MIN_INSTANCE_AREA_PX)
            if inst.class_id == 1
        )
        pr_inst_1l = sum(
            1
            for inst in semantic_mask_to_instances(pred_mask, min_area_px=MIN_INSTANCE_AREA_PX)
            if inst.class_id == 1
        )
        gt_1l_instances += gt_inst_1l
        pred_1l_instances += pr_inst_1l

        if int(gt_mask.max()) == 0:
            empty_tiles_total += 1
            if pr_inst_1l >= 1:
                empty_tiles_with_1l_fp += 1

    if is_gpu:
        peak_alloc_mb = float(torch.cuda.max_memory_allocated() / (1024.0 ** 2))
        peak_resv_mb = float(torch.cuda.max_memory_reserved() / (1024.0 ** 2))
    else:
        peak_alloc_mb = 0.0
        peak_resv_mb = 0.0

    per_class: dict[str, dict[str, Any]] = {}
    ious = []
    f1s = []
    for cid in (1, 2, 3, 4):
        t, fpos, fneg = tp[cid], fp[cid], fn[cid]
        iou = float(t / (t + fpos + fneg)) if (t + fpos + fneg) > 0 else 0.0
        f1 = float((2 * t) / (2 * t + fpos + fneg)) if (2 * t + fpos + fneg) > 0 else 0.0
        prec = float(t / (t + fpos)) if (t + fpos) > 0 else 0.0
        rec = float(t / (t + fneg)) if (t + fneg) > 0 else 0.0
        per_class[f"{cid}L"] = {
            "iou": iou,
            "dice": f1,
            "f1": f1,
            "precision": prec,
            "recall": rec,
            "tp": int(t),
            "fp": int(fpos),
            "fn": int(fneg),
        }
        ious.append(iou)
        f1s.append(f1)

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(lat_arr)) if lat_arr.size else 0.0
    empty_fp_rate = (
        float(empty_tiles_with_1l_fp / empty_tiles_total) if empty_tiles_total > 0 else 0.0
    )

    return {
        "detector_name": det.name,
        "device": det.device,
        "eval_key": eval_key,
        "num_tiles": len(tiles),
        "per_class": per_class,
        "iou_1L": per_class["1L"]["iou"],
        "dice_1L": per_class["1L"]["dice"],
        "f1_1L": per_class["1L"]["f1"],
        "precision_1L": per_class["1L"]["precision"],
        "recall_1L": per_class["1L"]["recall"],
        "macro_iou_1_4": float(np.mean(ious)),
        "macro_f1_1_4": float(np.mean(f1s)),
        "instance_1L": {
            "min_area_px": MIN_INSTANCE_AREA_PX,
            "gt_1L_instances": int(gt_1l_instances),
            "pred_1L_instances": int(pred_1l_instances),
            "empty_tiles_total": int(empty_tiles_total),
            "empty_tiles_with_1L_fp": int(empty_tiles_with_1l_fp),
            "empty_tile_fp_rate": empty_fp_rate,
        },
        "runtime": {
            "mean_ms": mean_ms,
            "std_ms": float(np.std(lat_arr)) if lat_arr.size else 0.0,
            "median_ms": float(np.median(lat_arr)) if lat_arr.size else 0.0,
            "p95_ms": float(np.percentile(lat_arr, 95.0)) if lat_arr.size else 0.0,
            "fps": float(1000.0 / mean_ms) if mean_ms > 0 else 0.0,
            "peak_vram_alloc_mb": round(peak_alloc_mb, 2),
            "peak_vram_reserved_mb": round(peak_resv_mb, 2),
        },
    }


def _compute_pareto_indices(points: list[tuple[float, float]]) -> list[int]:
    """Return indices of Pareto-optimal points (minimize latency x, maximize Dice y)."""
    pareto = []
    for i, (xi, yi) in enumerate(points):
        dominated = False
        for j, (xj, yj) in enumerate(points):
            if i == j:
                continue
            if xj <= xi and yj >= yi and (xj < xi or yj > yi):
                dominated = True
                break
        if not dominated:
            pareto.append(i)
    pareto.sort(key=lambda idx: points[idx][0])
    return pareto


def save_pareto_figure(results: dict[str, dict[str, Any]], out_path: Path) -> None:
    """Save FIG-05: 2-panel Pareto frontier + leakage-free cross-setup generalization plot."""
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15.5, 6.2), dpi=150)

    # --- Left Panel: Accuracy vs. Latency Pareto Frontier (Real_GrapheneH/test) ---
    palette = {
        "2DMatGMM": "#7B8794",
        "Unet-GPU-AMP": "#00897B",
        "Unet-ONNX-CPU": "#1976D2",
        "MaskTerial": "#D84315",
    }
    markers = {
        "2DMatGMM": "s",
        "Unet-GPU-AMP": "o",
        "Unet-ONNX-CPU": "^",
        "MaskTerial": "D",
    }
    display_labels = {
        "2DMatGMM": "2DMatGMM (CPU)",
        "Unet-GPU-AMP": "U-Net GPU (RTX 3050)",
        "Unet-ONNX-CPU": "U-Net ONNX (CPU, n=100 strat.)",
        "MaskTerial": "MaskTerial (RTX 3050)",
    }

    specs_left = [
        ("2DMatGMM", "Real_GrapheneH_test_all"),
        ("Unet-GPU-AMP", "Real_GrapheneH_test_all"),
        ("Unet-ONNX-CPU", "Real_GrapheneH_test_onnx100"),
        ("MaskTerial", "Real_GrapheneH_test_all"),
    ]
    pts: list[tuple[float, float]] = []
    entries_left: list[tuple[str, dict[str, Any]]] = []
    for det_name, eval_key in specs_left:
        r = results[det_name][eval_key]
        x = r["runtime"]["mean_ms"]
        y = r["dice_1L"]
        pts.append((x, y))
        entries_left.append((det_name, r))

    # Draw dashed Pareto frontier
    pareto_idx = _compute_pareto_indices(pts)
    if len(pareto_idx) >= 2:
        px = [pts[i][0] for i in pareto_idx]
        py = [pts[i][1] for i in pareto_idx]
        ax_l.plot(
            px, py, linestyle="--", linewidth=1.8, color="#333333", alpha=0.65,
            label="Pareto frontier", zorder=2,
        )

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x_span = max(xs) - min(xs)
    x_pad = max(120.0, 0.24 * x_span)
    y_min = max(0.0, min(ys) - 0.14)
    y_max = min(1.02, max(ys) + 0.14)

    # Smart non-overlapping annotation offsets (in points)
    offset_map = {
        "Unet-GPU-AMP": (14, -36),
        "2DMatGMM": (14, -36),
        "MaskTerial": (-155, -42),
        "Unet-ONNX-CPU": (-155, 16),
    }
    for (det_name, r), (x, y) in zip(entries_left, pts):
        vram = r["runtime"]["peak_vram_alloc_mb"]
        vram_s = f"{vram:.0f} MB VRAM" if vram > 0 else "0 MB VRAM (CPU)"
        marker_size = 180 if vram <= 0 else 180 + min(260, vram * 0.045)
        ax_l.scatter(
            x, y,
            s=marker_size,
            color=palette[det_name],
            marker=markers[det_name],
            edgecolor="black",
            linewidth=1.1,
            zorder=4,
            label=display_labels[det_name],
        )
        dx, dy = offset_map.get(det_name, (12, 12))
        text = (
            f"{display_labels[det_name]}\n"
            f"1L Dice={y:.3f} | IoU={r['iou_1L']:.3f}\n"
            f"{x:.0f} ms/tile | {vram_s}"
        )
        ax_l.annotate(
            text,
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor=palette[det_name], alpha=0.92, lw=1.0),
            arrowprops=dict(arrowstyle="-", color="#666666", lw=0.8),
            zorder=5,
        )

    ax_l.set_xlim(max(0.0, min(xs) - 0.14 * x_span), max(xs) + x_pad)
    ax_l.set_ylim(y_min, y_max)
    ax_l.set_xlabel("Mean Full-Tile Latency (ms/tile, lower is better)", fontsize=10.5)
    ax_l.set_ylabel("Pooled 1-Layer Dice / F1 (higher is better)", fontsize=10.5)
    ax_l.set_title("Accuracy vs. Latency Pareto Frontier\n(Real_GrapheneH/test, 1200x1920)", fontsize=11.5, fontweight="bold")
    ax_l.grid(alpha=0.3, linestyle=":")

    # --- Right Panel: Leakage-Free Cross-Setup Generalization ---
    domain_specs = [
        ("H -> H\n(in-domain, n=480)", "Real_GrapheneH_test_all"),
        ("H -> M dedup\n(n=71)", "Real_GrapheneM_test_dedup"),
        ("H -> L dedup\n(n=300 strat.)", "Real_GrapheneL_test_dedup300"),
    ]
    bar_dets = [
        ("2DMatGMM", "2DMatGMM (CPU)"),
        ("Unet-GPU-AMP", "U-Net GPU (AMP)"),
        ("MaskTerial", "MaskTerial (GPU)"),
    ]
    x_pos = np.arange(len(domain_specs))
    width = 0.255

    for i, (det_name, label) in enumerate(bar_dets):
        vals = [results[det_name][ek]["dice_1L"] for _dl, ek in domain_specs]
        macro_vals = [results[det_name][ek]["macro_f1_1_4"] for _dl, ek in domain_specs]
        bars = ax_r.bar(
            x_pos + (i - 1) * width,
            vals,
            width=width * 0.94,
            color=palette[det_name],
            edgecolor="black",
            linewidth=0.7,
            label=label,
            zorder=3,
        )
        for bar, v, mf1 in zip(bars, vals, macro_vals):
            ax_r.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.014,
                f"{v:.3f}\n(M:{mf1:.2f})",
                ha="center",
                va="bottom",
                fontsize=7.1,
                fontweight="bold",
                color="#222222",
            )

    ax_r.set_xticks(x_pos)
    ax_r.set_xticklabels([dl for dl, _ek in domain_specs], fontsize=9.8)
    ax_r.set_ylim(0.0, 1.15)
    ax_r.set_ylabel("Pooled 1-Layer Dice / F1  (annot: M = Macro F1 1L-4L)", fontsize=10.2)
    ax_r.set_title("Leakage-Free Cross-Setup Generalization\n(H-trained models on deduplicated M & L test sets)", fontsize=11.5, fontweight="bold")
    ax_r.grid(axis="y", alpha=0.3, linestyle=":", zorder=0)
    ax_r.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=3,
        fontsize=8.3,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
    )

    fig.suptitle(
        "FIG-05 — Layer 2A Detector Benchmark: Accuracy-Latency Tradeoff & Cross-Setup Robustness",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def print_markdown_tables(results: dict[str, dict[str, Any]]) -> None:
    print("\n### Table 1 — In-Domain `Real_GrapheneH/test` Comparison")
    print(
        "| Detector | Device | n | `1L` IoU | `1L` Dice | `1L` P / R | Macro F1 (1–4) | "
        "GT/Pred `1L` Inst | Empty FP% | Latency ms (mean±std) | Peak VRAM (MB) |"
    )
    print("| :--- | :---: | ---: | ---: | ---: | :---: | ---: | :---: | ---: | :---: | ---: |")
    for det_name, eval_key in [
        ("2DMatGMM", "Real_GrapheneH_test_all"),
        ("Unet-GPU-AMP", "Real_GrapheneH_test_all"),
        ("Unet-ONNX-CPU", "Real_GrapheneH_test_onnx100"),
        ("MaskTerial", "Real_GrapheneH_test_all"),
    ]:
        r = results[det_name][eval_key]
        rt = r["runtime"]
        inst = r["instance_1L"]
        vram_s = f"{rt['peak_vram_alloc_mb']:.1f}" if rt["peak_vram_alloc_mb"] > 0 else "0.0"
        print(
            f"| `{det_name}` | `{r['device']}` | {r['num_tiles']} | {r['iou_1L']:.4f} | "
            f"{r['dice_1L']:.4f} | {r['precision_1L']:.3f} / {r['recall_1L']:.3f} | "
            f"{r['macro_f1_1_4']:.4f} | {inst['gt_1L_instances']} / {inst['pred_1L_instances']} | "
            f"{inst['empty_tile_fp_rate']*100:.1f}% | {rt['mean_ms']:.1f} ± {rt['std_ms']:.1f} | {vram_s} |"
        )

    print("\n### Table 2 — Leakage-Free Cross-Setup Domain Shift (`H -> H`, `H -> M dedup`, `H -> L dedup`)")
    print(
        "| Detector | Domain | n | `1L` IoU | `1L` Dice | Macro IoU | Macro F1 | Empty FP% | Mean ms |"
    )
    print("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for eval_key, label in [
        ("Real_GrapheneH_test_all", "H -> H"),
        ("Real_GrapheneM_test_dedup", "H -> M dedup"),
        ("Real_GrapheneL_test_dedup300", "H -> L dedup"),
    ]:
        for det_name in ("2DMatGMM", "Unet-GPU-AMP", "MaskTerial"):
            r = results[det_name][eval_key]
            inst = r["instance_1L"]
            print(
                f"| `{det_name}` | {label} | {r['num_tiles']} | {r['iou_1L']:.4f} | "
                f"{r['dice_1L']:.4f} | {r['macro_iou_1_4']:.4f} | {r['macro_f1_1_4']:.4f} | "
                f"{inst['empty_tile_fp_rate']*100:.1f}% | {r['runtime']['mean_ms']:.1f} |"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run leakage-free multi-split detector benchmark.")
    parser.add_argument("--force", action="store_true", help="Recompute cached results and manifests.")
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    adapter = ZenodoMaskTerialAdapter()
    manifests, tile_lists = build_or_load_manifests(adapter, force=args.force)

    all_results: dict[str, dict[str, Any]] = {}

    for det_name, eval_keys in EVAL_SCHEDULE:
        all_results[det_name] = {}
        missing_keys = []
        for ek in eval_keys:
            cpath = CACHE_DIR / f"{det_name}__{ek}.json"
            if cpath.is_file() and not args.force:
                all_results[det_name][ek] = json.loads(cpath.read_text(encoding="utf-8"))
                print(f"[CACHE HIT] {det_name} | {ek}")
            else:
                missing_keys.append(ek)

        if not missing_keys:
            continue

        print(f"\n=== Initializing detector: {det_name} (running {missing_keys}) ===")
        det = _build_detector(det_name)
        try:
            # 1 untimed warmup tile from H_test_all
            warmup_rgb = adapter.load_tile_image(tile_lists["Real_GrapheneH_test_all"][0])
            _ = det.predict(warmup_rgb)

            for ek in missing_keys:
                res = _evaluate_split(det, adapter, ek, tile_lists[ek])
                cpath = CACHE_DIR / f"{det_name}__{ek}.json"
                cpath.write_text(json.dumps(res, indent=2), encoding="utf-8")
                all_results[det_name][ek] = res
                print(
                    f"[DONE] {det_name} | {ek}: 1L IoU={res['iou_1L']:.4f}, Dice={res['dice_1L']:.4f}, "
                    f"MacroF1={res['macro_f1_1_4']:.4f}, mean={res['runtime']['mean_ms']:.1f} ms/tile, "
                    f"VRAM={res['runtime']['peak_vram_alloc_mb']:.1f} MB",
                    flush=True,
                )
        finally:
            det.close()
            del det
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    payload = {
        "seed": SEED,
        "min_instance_area_px": MIN_INSTANCE_AREA_PX,
        "manifests_summary": {
            k: {sk: sv for sk, sv in v.items() if sk != "tile_ids"}
            for k, v in manifests["manifests"].items()
        },
        "exclusions_applied": manifests["exclusions_applied"],
        "results": all_results,
        "saved_figure": str(FIG_PARETO.relative_to(REPO_ROOT)),
    }
    SUMMARY_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    save_pareto_figure(all_results, FIG_PARETO)
    print_markdown_tables(all_results)
    print(f"\nSaved JSON   : {SUMMARY_JSON}")
    print(f"Saved Figure : {FIG_PARETO}")


if __name__ == "__main__":
    main()
