"""Verification & visual proof for Layer 0 (adapters) and Layer 1 (optical pre-flight gate).

Outputs:
    - Terminal latency and before-vs-after tables
    - results/eda/preflight_metrics.json
    - results/eda/preflight_before_after.png (150 DPI)
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.adapters import ZenodoMaskTerialAdapter
from src.preflight import OpticalPreflightGate, compute_vignetting_drop_pct

SEED = 42
SAMPLE_SIZE = 50
SPLITS = ["Real_GrapheneH", "Real_GrapheneM", "Real_GrapheneL", "Real_hBN_Thin"]
OUT_DIR = REPO_ROOT / "results" / "eda"
OUT_JSON = OUT_DIR / "preflight_metrics.json"
OUT_FIG = OUT_DIR / "preflight_before_after.png"


def _dist_stats(values: list[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"count": 0, "mean": None, "std": None, "median": None, "p95": None}
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95.0)),
    }


def _finalize_pooled(n: int, s: np.ndarray, sq: np.ndarray) -> dict[str, Any]:
    if n == 0:
        return {"pixels": 0, "mean_rgb": None, "std_rgb": None}
    mean = s / n
    var = np.maximum(sq / n - np.square(mean), 0.0)
    std = np.sqrt(var)
    return {
        "pixels": int(n),
        "mean_rgb": [float(x) for x in mean],
        "std_rgb": [float(x) for x in std],
    }


def main() -> None:
    np.random.seed(SEED)
    random.seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    adapter = ZenodoMaskTerialAdapter()
    gate = OpticalPreflightGate()

    results: dict[str, Any] = {
        "seed": SEED,
        "sample_size_requested": SAMPLE_SIZE,
        "focus_threshold": gate.focus_threshold,
        "max_clipped_fraction": gate.max_clipped_frac,
        "splits": {},
    }
    vis_examples: dict[str, dict[str, Any]] = {}

    for split in SPLITS:
        scan = adapter.load_scan(split, subset="test")
        flake_tiles = []
        for tile in tqdm(scan.tiles, desc=f"Filter flakes ({split})", leave=False):
            mask = adapter.load_tile_mask(tile)
            if mask is not None and int(mask.max()) > 0:
                flake_tiles.append(tile)

        flake_tiles.sort(key=lambda t: t.tile_id)
        rng = random.Random(SEED)
        if len(flake_tiles) > SAMPLE_SIZE:
            sampled = rng.sample(flake_tiles, SAMPLE_SIZE)
            sampled.sort(key=lambda t: t.tile_id)
        else:
            sampled = flake_tiles

        latencies: list[float] = []
        focus_scores: list[float] = []
        focus_passes = 0
        sat_passes = 0
        both_passes = 0
        vig_raw_full: list[float] = []
        vig_after_full: list[float] = []
        vig_raw_bg: list[float] = []
        vig_after_bg: list[float] = []

        # Exact pooled 1-Layer pixel contrast accumulators (float64)
        n_1l = 0
        naive_sum = np.zeros(3, dtype=np.float64)
        naive_sq = np.zeros(3, dtype=np.float64)
        l1_sum = np.zeros(3, dtype=np.float64)
        l1_sq = np.zeros(3, dtype=np.float64)
        imgs_with_1l = 0

        best_vis: dict[str, Any] | None = None
        best_score = -1.0

        for tile in tqdm(sampled, desc=f"Layer 1 ({split})", leave=False):
            rgb_u8 = adapter.load_tile_image(tile)
            mask = adapter.load_tile_mask(tile)
            assert mask is not None

            res = gate.run(rgb_u8)
            latencies.append(res.latency_ms)
            focus_scores.append(res.focus_score)
            focus_passes += int(res.focus_ok)
            sat_passes += int(res.saturation_ok)
            both_passes += int(res.passed)

            vig_raw_full.append(res.vignetting_before_pct)
            vig_after_full.append(res.vignetting_after_pct)

            bg_mask = mask == 0
            vig_raw_bg.append(compute_vignetting_drop_pct(rgb_u8, bg_mask))
            vig_after_bg.append(compute_vignetting_drop_pct(res.devignetted_rgb, bg_mask))

            mono_mask = mask == 1
            if np.any(mono_mask):
                imgs_with_1l += 1
                rgb_f32 = rgb_u8.astype(np.float32)
                non_black = np.any(rgb_f32 != 0.0, axis=-1)
                valid_bg = bg_mask & non_black
                if not np.any(valid_bg):
                    valid_bg = bg_mask

                if np.any(valid_bg):
                    i_sub = np.median(rgb_f32[valid_bg], axis=0).astype(np.float32)
                    i_sub_safe = np.maximum(i_sub, 1.0)
                    c_naive = ((i_sub_safe - rgb_f32[mono_mask]) / i_sub_safe).astype(np.float64)
                    c_l1 = res.contrast_map[mono_mask].astype(np.float64)

                    n_1l += int(c_naive.shape[0])
                    naive_sum += c_naive.sum(axis=0)
                    naive_sq += np.square(c_naive).sum(axis=0)
                    l1_sum += c_l1.sum(axis=0)
                    l1_sq += np.square(c_l1).sum(axis=0)

                # Choose visually informative tile: contains 1L + strongest raw vignetting
                cand_score = abs(res.vignetting_before_pct) + 0.001 * min(int(mono_mask.sum()), 5000)
                if cand_score > best_score:
                    best_score = cand_score
                    best_vis = {
                        "tile_id": tile.tile_id,
                        "rgb_u8": rgb_u8,
                        "bg_plane": res.bg_plane,
                        "devignetted_rgb": res.devignetted_rgb,
                        "contrast_map": res.contrast_map,
                        "vig_before": res.vignetting_before_pct,
                        "vig_after": res.vignetting_after_pct,
                        "focus_score": res.focus_score,
                        "material": tile.material,
                    }

        vis_examples[split] = best_vis  # type: ignore[assignment]
        n_samp = len(sampled)
        results["splits"][split] = {
            "total_flake_tiles_in_test": len(flake_tiles),
            "sample_size": n_samp,
            "images_with_1L": imgs_with_1l,
            "latency_ms": _dist_stats(latencies),
            "focus_score": _dist_stats(focus_scores),
            "focus_pass_rate_pct": float(100.0 * focus_passes / n_samp) if n_samp else 0.0,
            "saturation_pass_rate_pct": float(100.0 * sat_passes / n_samp) if n_samp else 0.0,
            "gate_pass_rate_pct": float(100.0 * both_passes / n_samp) if n_samp else 0.0,
            "vignetting_full_frame_raw_pct": _dist_stats(vig_raw_full),
            "vignetting_full_frame_after_pct": _dist_stats(vig_after_full),
            "vignetting_bg_only_raw_pct": _dist_stats(vig_raw_bg),
            "vignetting_bg_only_after_pct": _dist_stats(vig_after_bg),
            "contrast_1L_naive_global_median_rgb": _finalize_pooled(n_1l, naive_sum, naive_sq),
            "contrast_1L_layer1_bg_plane_rgb": _finalize_pooled(n_1l, l1_sum, l1_sq),
        }

    # Save JSON
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Render 4x4 visual proof grid
    fig, axes = plt.subplots(4, 4, figsize=(18, 12.6), dpi=150)
    col_titles = [
        "Raw RGB",
        "Fitted 2D Substrate Plane",
        "De-vignetted RGB (Layer 1)",
        "Signed Contrast Map (RdBu_r)",
    ]
    last_im = None
    for row_idx, split in enumerate(SPLITS):
        ex = vis_examples[split]
        if ex is None:
            continue
        is_hbn = ex["material"] == "hbn"
        ch_idx = 2 if is_hbn else 1
        ch_name = "Blue" if is_hbn else "Green"

        raw_rgb = ex["rgb_u8"]
        bg_u8 = np.clip(ex["bg_plane"], 0.0, 255.0).astype(np.uint8)
        bg_span = float(np.max(ex["bg_plane"]) - np.min(ex["bg_plane"]))
        dev_rgb = ex["devignetted_rgb"]
        c_slice = ex["contrast_map"][:, :, ch_idx]

        panels = [
            (raw_rgb, f"{col_titles[0]}\n{ex['tile_id'][:8]}.. | vig={ex['vig_before']:+.2f}% | lap={ex['focus_score']:.1f}"),
            (bg_u8, f"{col_titles[1]}\nRGB range span={bg_span:.1f} DN"),
            (dev_rgb, f"{col_titles[2]}\nvig={ex['vig_after']:+.2f}%"),
            (c_slice, f"{col_titles[3]} [{ch_name}]\nmin={c_slice.min():+.3f}, max={c_slice.max():+.3f}"),
        ]

        for col_idx, (img, title) in enumerate(panels):
            ax = axes[row_idx, col_idx]
            if col_idx == 3:
                last_im = ax.imshow(img, cmap="RdBu_r", vmin=-0.35, vmax=0.35)
            else:
                ax.imshow(img)
            ax.set_title(title, fontsize=9.0, pad=6)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#444444")
                spine.set_linewidth(0.8)
            if col_idx == 0:
                ax.set_ylabel(split, fontsize=11, fontweight="bold", labelpad=8)

    fig.suptitle(
        "Layer 1 Optical Pre-Flight Gate: Before vs. After 2D Substrate De-vignetting & Signed Contrast",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.05, right=0.92, top=0.91, bottom=0.03, wspace=0.08, hspace=0.28)
    if last_im is not None:
        cbar_ax = fig.add_axes([0.935, 0.15, 0.015, 0.68])
        cbar = fig.colorbar(last_im, cax=cbar_ax)
        cbar.set_label("Signed Optical Contrast C = (I_bg - I_rgb) / I_bg", fontsize=10)
    fig.savefig(OUT_FIG, dpi=150)
    plt.close(fig)

    # Print clean terminal tables
    sep = "=" * 110
    subsep = "-" * 110
    print(f"\n{sep}")
    print("LAYER 0 + LAYER 1 VERIFICATION — LATENCY, QC GATES & VIGNETTING (BEFORE vs. AFTER)")
    print(sep)
    print(
        f"{'Split':<15} {'N':>3} {'Lat ms':>13} {'Focus%':>7} {'Sat%':>6} "
        f"{'VigRaw(full)':>17} {'VigL1(full)':>17} {'VigRaw(BG)':>15} {'VigL1(BG)':>15}"
    )
    print(subsep)
    for split in SPLITS:
        s = results["splits"][split]
        lat = s["latency_ms"]
        rf = s["vignetting_full_frame_raw_pct"]
        af = s["vignetting_full_frame_after_pct"]
        rb = s["vignetting_bg_only_raw_pct"]
        ab = s["vignetting_bg_only_after_pct"]
        print(
            f"{split:<15} {s['sample_size']:>3} "
            f"{lat['mean']:>5.1f} (p95 {lat['p95']:>4.1f}) "
            f"{s['focus_pass_rate_pct']:>6.1f}% {s['saturation_pass_rate_pct']:>5.1f}% "
            f"{rf['mean']:>+6.2f}+/-{rf['std']:<5.2f}% "
            f"{af['mean']:>+6.2f}+/-{af['std']:<5.2f}% "
            f"{rb['mean']:>+5.2f}+/-{rb['std']:<4.2f}% "
            f"{ab['mean']:>+5.2f}+/-{ab['std']:<4.2f}%"
        )

    print(f"\n{sep}")
    print("1-LAYER SIGNED RGB OPTICAL CONTRAST: NAIVE GLOBAL MEDIAN vs. LAYER 1 2D SUBSTRATE PLANE")
    print(sep)
    print(
        f"{'Split':<15} {'Method':<8} {'Px':>8} "
        f"{'R (mean+/-std)':<20} {'G (mean+/-std)':<20} {'B (mean+/-std)':<20}"
    )
    print(subsep)
    for split in SPLITS:
        s = results["splits"][split]
        for label, key in [
            ("Naive", "contrast_1L_naive_global_median_rgb"),
            ("Layer1", "contrast_1L_layer1_bg_plane_rgb"),
        ]:
            c = s[key]
            if c["mean_rgb"] is None:
                continue
            m, sd = c["mean_rgb"], c["std_rgb"]
            print(
                f"{split:<15} {label:<8} {c['pixels']:>8} "
                f"{m[0]:+.4f} +/- {sd[0]:.4f}   "
                f"{m[1]:+.4f} +/- {sd[1]:.4f}   "
                f"{m[2]:+.4f} +/- {sd[2]:.4f}"
            )
    print(sep)
    print(f"Saved JSON   : {OUT_JSON}")
    print(f"Saved Figure : {OUT_FIG}")


if __name__ == "__main__":
    main()
