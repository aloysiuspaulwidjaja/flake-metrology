"""Day 4 Part A verification: fit GMM on Real_GrapheneH/train (372 tiles) & smoke-test
all 4 unified BaseDetector implementations SEQUENTIALLY on 5 Real_GrapheneH/val tiles.

NEVER touches any test split.

Outputs:
    - weights/gmm/gmm_graphene_h.json (if not already present)
    - results/benchmarks/detectors_smoke_val.json
    - Terminal ASCII comparison table
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.adapters import ZenodoMaskTerialAdapter
from src.detectors import (
    BaseDetector,
    DetectionResult,
    FlakeInstance,
    GMMFlakeDetector,
    MaskTerialDetector,
    OnnxUnetFlakeDetector,
    UnetFlakeDetector,
    semantic_mask_to_instances,
)

SEED = 42
NUM_VAL_TILES = 5
SPLIT_JSON = REPO_ROOT / "results" / "unet" / "train_val_split.json"
GMM_PARAMS_PATH = REPO_ROOT / "weights" / "gmm" / "gmm_graphene_h.json"
UNET_CKPT_PATH = REPO_ROOT / "weights" / "unet" / "best.pth"
ONNX_PATH = REPO_ROOT / "weights" / "unet" / "unet_graphene.onnx"
OUT_JSON = REPO_ROOT / "results" / "benchmarks" / "detectors_smoke_val.json"


def _assert_contract(res: DetectionResult, expected_shape: tuple[int, int]) -> None:
    assert isinstance(res, DetectionResult), f"Expected DetectionResult, got {type(res)}"
    assert res.semantic_mask.shape == expected_shape, (
        f"{res.detector_name}: bad shape {res.semantic_mask.shape} != {expected_shape}"
    )
    assert res.semantic_mask.dtype == np.uint8, (
        f"{res.detector_name}: bad dtype {res.semantic_mask.dtype} != uint8"
    )
    uniq = set(np.unique(res.semantic_mask).tolist())
    assert uniq.issubset({0, 1, 2, 3, 4}), (
        f"{res.detector_name}: unexpected mask classes {sorted(uniq)}"
    )
    assert isinstance(res.instances, list), f"{res.detector_name}: instances must be list"
    h, w = expected_shape
    for inst in res.instances:
        assert isinstance(inst, FlakeInstance), f"Invalid instance type: {type(inst)}"
        assert 1 <= inst.class_id <= 4, f"Invalid class_id {inst.class_id}"
        assert inst.area_px > 0, f"Invalid area_px {inst.area_px}"
        assert 0.0 <= inst.confidence <= 1.0, f"Invalid confidence {inst.confidence}"
        x0, y0, x1, y1 = inst.bbox_xyxy
        assert 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h, f"Invalid bbox {inst.bbox_xyxy}"
    assert res.latency_ms > 0.0, f"{res.detector_name}: non-positive latency {res.latency_ms}"


def _build_detector(key: str) -> BaseDetector:
    if key == "gmm":
        return GMMFlakeDetector.load(GMM_PARAMS_PATH)
    if key == "maskterial":
        return MaskTerialDetector(device="cuda")
    if key == "unet_gpu":
        return UnetFlakeDetector(UNET_CKPT_PATH, device="cuda", use_amp=True)
    if key == "unet_onnx":
        return OnnxUnetFlakeDetector(ONNX_PATH)
    raise ValueError(f"Unknown detector key: {key}")


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    # 1. Load Real_GrapheneH/train split strictly from train_val_split.json (NEVER test)
    split_data = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    train_ids = set(split_data["train_tile_ids"])
    val_ids = set(split_data["val_tile_ids"])
    assert len(train_ids & val_ids) == 0

    adapter = ZenodoMaskTerialAdapter()
    scan = adapter.load_scan("Real_GrapheneH", subset="train")
    train_tiles = sorted([t for t in scan.tiles if t.tile_id in train_ids], key=lambda t: t.tile_id)
    val_tiles = sorted([t for t in scan.tiles if t.tile_id in val_ids], key=lambda t: t.tile_id)
    print(f"Loaded split: {len(train_tiles)} train / {len(val_tiles)} val (Real_GrapheneH/train ONLY)")

    # 2. Fit & save classical 2DMatGMM baseline strictly on the 372 train tiles if absent
    if not GMM_PARAMS_PATH.is_file():
        print(f"Fitting 2DMatGMM on {len(train_tiles)} training tiles...")
        gmm = GMMFlakeDetector.fit_from_tiles(adapter, train_tiles, seed=SEED)
        gmm.save(GMM_PARAMS_PATH)
        print(f"Saved fitted GMM params -> {GMM_PARAMS_PATH}")
        gmm.close()
    else:
        print(f"Using cached GMM params: {GMM_PARAMS_PATH}")

    # 3. Pick 5 deterministic 1L-containing val tiles + 1 distinct warmup tile
    mono_val = []
    for tile in val_tiles:
        mask = adapter.load_tile_mask(tile)
        if mask is not None and np.any(mask == 1):
            mono_val.append(tile)
    mono_val.sort(key=lambda t: t.tile_id)
    rng = random.Random(SEED)
    sampled_tiles = sorted(rng.sample(mono_val, NUM_VAL_TILES), key=lambda t: t.tile_id)
    sampled_ids = {t.tile_id for t in sampled_tiles}
    warmup_tile = next(t for t in mono_val if t.tile_id not in sampled_ids)

    warmup_rgb = adapter.load_tile_image(warmup_tile)
    val_pairs = [
        (t, adapter.load_tile_image(t), adapter.load_tile_mask(t))
        for t in sampled_tiles
    ]
    gt_total_1l_inst = 0
    for _t, _rgb, gt in val_pairs:
        assert gt is not None
        gt_total_1l_inst += sum(
            1 for inst in semantic_mask_to_instances(gt, min_area_px=50) if inst.class_id == 1
        )

    # 4. Run all 4 detectors SEQUENTIALLY, closing each before starting the next
    detector_keys = ["gmm", "maskterial", "unet_gpu", "unet_onnx"]
    results_list: list[dict[str, Any]] = []

    for key in detector_keys:
        print(f"\n--- Running detector: {key} ---")
        det = _build_detector(key)
        try:
            # 1 untimed warmup tile
            warm_res = det.predict(warmup_rgb)
            _assert_contract(warm_res, warmup_rgb.shape[:2])

            is_gpu = det.device == "cuda" and torch.cuda.is_available()
            if is_gpu:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()

            latencies: list[float] = []
            inter_1l = 0
            union_1l = 0
            denom_1l = 0
            pred_1l_inst = 0
            per_tile: list[dict[str, Any]] = []

            for tile, rgb, gt in val_pairs:
                assert gt is not None
                res = det.predict(rgb)
                _assert_contract(res, (1200, 1920))
                latencies.append(res.latency_ms)

                gt_1l = gt == 1
                pr_1l = res.semantic_mask == 1
                i_px = int(np.sum(gt_1l & pr_1l))
                g_px = int(np.sum(gt_1l))
                p_px = int(np.sum(pr_1l))
                u_px = g_px + p_px - i_px

                inter_1l += i_px
                union_1l += u_px
                denom_1l += g_px + p_px

                n_pr_1l = sum(1 for inst in res.instances if inst.class_id == 1)
                n_gt_1l = sum(
                    1
                    for inst in semantic_mask_to_instances(gt, min_area_px=50)
                    if inst.class_id == 1
                )
                pred_1l_inst += n_pr_1l
                per_tile.append(
                    {
                        "tile_id": tile.tile_id,
                        "latency_ms": round(res.latency_ms, 2),
                        "iou_1L": float(i_px / u_px) if u_px > 0 else 1.0,
                        "dice_1L": float(2.0 * i_px / (g_px + p_px)) if (g_px + p_px) > 0 else 1.0,
                        "pred_1L_instances": n_pr_1l,
                        "gt_1L_instances": n_gt_1l,
                        "total_pred_instances": len(res.instances),
                    }
                )

            if is_gpu:
                peak_alloc_mb = float(torch.cuda.max_memory_allocated() / (1024.0 ** 2))
                peak_resv_mb = float(torch.cuda.max_memory_reserved() / (1024.0 ** 2))
            else:
                peak_alloc_mb = 0.0
                peak_resv_mb = 0.0

            pooled_iou = float(inter_1l / union_1l) if union_1l > 0 else 1.0
            pooled_dice = float(2.0 * inter_1l / denom_1l) if denom_1l > 0 else 1.0

            entry = {
                "detector_name": det.name,
                "device": det.device,
                "mean_latency_ms": float(np.mean(latencies)),
                "std_latency_ms": float(np.std(latencies)),
                "peak_vram_allocated_mb": round(peak_alloc_mb, 2),
                "peak_vram_reserved_mb": round(peak_resv_mb, 2),
                "pooled_iou_1L": pooled_iou,
                "pooled_dice_1L": pooled_dice,
                "pred_1L_instances": int(pred_1l_inst),
                "gt_1L_instances": int(gt_total_1l_inst),
                "contract_assertions_passed": True,
                "per_tile": per_tile,
            }
            results_list.append(entry)
            print(
                f"  {det.name} ({det.device}): {entry['mean_latency_ms']:.1f} ms/tile | "
                f"VRAM={peak_alloc_mb:.1f} MB | 1L IoU={pooled_iou:.3f} Dice={pooled_dice:.3f} | "
                f"1L inst={pred_1l_inst}/{gt_total_1l_inst}"
            )
        finally:
            det.close()

    payload = {
        "seed": SEED,
        "split_used": "Real_GrapheneH/val",
        "gmm_fit_split": f"Real_GrapheneH/train ({len(train_tiles)} tiles)",
        "gmm_params_path": str(GMM_PARAMS_PATH.relative_to(REPO_ROOT)),
        "warmup_tile_id": warmup_tile.tile_id,
        "val_tile_ids": [t.tile_id for t in sampled_tiles],
        "gt_total_1L_instances": int(gt_total_1l_inst),
        "detectors": results_list,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # 5. Concise summary table
    sep = "=" * 98
    print(f"\n{sep}")
    print("UNIFIED BASEDETECTOR CONTRACT & SMOKE VERIFICATION (Real_GrapheneH/val, 5 tiles)")
    print(sep)
    print(
        f"{'Detector':<16} {'Device':<7} {'Mean ms/tile':>13} {'Peak VRAM MB':>14} "
        f"{'Pooled 1L IoU':>14} {'Pooled 1L Dice':>15} {'Pred/GT 1L':>12}"
    )
    print("-" * 98)
    for r in results_list:
        vram_s = (
            f"{r['peak_vram_allocated_mb']:.1f}"
            if r["peak_vram_allocated_mb"] > 0
            else "0.0 (CPU)"
        )
        print(
            f"{r['detector_name']:<16} {r['device']:<7} {r['mean_latency_ms']:>13.1f} "
            f"{vram_s:>14} {r['pooled_iou_1L']:>14.3f} {r['pooled_dice_1L']:>15.3f} "
            f"{r['pred_1L_instances']}/{r['gt_1L_instances']:>10}"
        )
    print(sep)
    print(f"All contract assertions passed! Saved: {OUT_JSON}")


if __name__ == "__main__":
    main()
