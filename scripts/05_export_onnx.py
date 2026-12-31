"""Export best ResNet18 U-Net to ONNX, verify numerical parity, and benchmark CPU vs GPU.

Uses ONLY Real_GrapheneH/val tiles from results/unet/train_val_split.json (never touches test).

Outputs:
    - weights/unet/unet_graphene.onnx
    - results/unet/onnx_benchmark.json
    - Terminal ASCII parity & latency comparison tables
"""

from __future__ import annotations

import gc
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import numpy as np
import onnx
import onnxruntime as ort
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.adapters import ZenodoMaskTerialAdapter
from src.detectors import (
    OnnxUnetFlakeDetector,
    UnetFlakeDetector,
    build_unet_model,
)

SEED = 42
NUM_WARMUP = 2
NUM_BENCH = 10
NUM_PARITY = 5

BEST_CKPT = REPO_ROOT / "weights" / "unet" / "best.pth"
ONNX_PATH = REPO_ROOT / "weights" / "unet" / "unet_graphene.onnx"
SPLIT_JSON = REPO_ROOT / "results" / "unet" / "train_val_split.json"
MASKTERIAL_SMOKE_JSON = REPO_ROOT / "results" / "benchmarks" / "maskterial_smoke.json"
OUT_JSON = REPO_ROOT / "results" / "unet" / "onnx_benchmark.json"


def _load_maskterial_ref_ms() -> float:
    if MASKTERIAL_SMOKE_JSON.is_file():
        data = json.loads(MASKTERIAL_SMOKE_JSON.read_text(encoding="utf-8"))
        val = data.get("summary", {}).get("latency_ms_mean")
        if val is not None:
            return float(val)
    return 1090.7


def _latency_summary(times_ms: list[float], ref_ms: float) -> dict[str, Any]:
    arr = np.asarray(times_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "times_ms": [round(float(x), 3) for x in arr.tolist()],
        "mean_ms": mean_ms,
        "std_ms": float(np.std(arr)),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95.0)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
        "fps": float(1000.0 / mean_ms) if mean_ms > 0 else None,
        "speedup_vs_maskterial": float(ref_ms / mean_ms) if mean_ms > 0 else None,
    }


def export_to_onnx(ckpt_path: Path, onnx_path: Path) -> dict[str, Any]:
    """Export trained ResNet18 U-Net checkpoint (CPU FP32) to dynamic-shape ONNX (opset 17)."""
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    encoder_name = str(cfg.get("encoder_name", "resnet18"))
    classes = int(cfg.get("classes", 5))

    model = build_unet_model(
        encoder_name=encoder_name, encoder_weights=None, classes=classes
    ).cpu().float()
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    dummy = torch.randn(1, 3, 1216, 1920, dtype=torch.float32)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Exporting {ckpt_path.name} -> {onnx_path.name} (opset 17, dynamic B/H/W)...")
    t0 = time.perf_counter()
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={
            "input": {0: "batch", 2: "height", 3: "width"},
            "logits": {0: "batch", 2: "height", 3: "width"},
        },
    )
    export_s = float(time.perf_counter() - t0)

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    pth_mb = float(ckpt_path.stat().st_size / (1024.0 ** 2))
    onnx_mb = float(onnx_path.stat().st_size / (1024.0 ** 2))
    print(
        f"ONNX export & checker OK in {export_s:.2f}s | "
        f".pth={pth_mb:.2f} MB | .onnx={onnx_mb:.2f} MB"
    )
    return {
        "encoder_name": encoder_name,
        "classes": classes,
        "best_epoch": int(ckpt.get("epoch", -1)),
        "opset_version": 17,
        "do_constant_folding": True,
        "dummy_input_shape": [1, 3, 1216, 1920],
        "dynamic_axes": {"batch": 0, "height": 2, "width": 3},
        "input_name": "input",
        "output_name": "logits",
        "export_time_s": round(export_s, 3),
        "onnx_checker_passed": True,
        "checkpoint_size_mb": round(pth_mb, 3),
        "onnx_size_mb": round(onnx_mb, 3),
        "onnx_version": str(onnx.__version__),
    }


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    maskterial_ref_ms = _load_maskterial_ref_ms()

    # 1. Export & validate ONNX
    export_info = export_to_onnx(BEST_CKPT, ONNX_PATH)

    # 2. Load Real_GrapheneH/val tiles ONLY (never touch test)
    split_data = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    val_ids = set(split_data["val_tile_ids"])
    adapter = ZenodoMaskTerialAdapter()
    scan_train = adapter.load_scan("Real_GrapheneH", subset="train")
    val_tiles = sorted([t for t in scan_train.tiles if t.tile_id in val_ids], key=lambda t: t.tile_id)
    assert len(val_tiles) == len(val_ids), "Mismatch loading val_tile_ids from train_val_split.json"

    rng = random.Random(SEED)
    chosen = rng.sample(val_tiles, NUM_WARMUP + NUM_BENCH)
    warmup_tiles = chosen[:NUM_WARMUP]
    bench_tiles = chosen[NUM_WARMUP:]
    parity_tiles = bench_tiles[:NUM_PARITY]

    print(
        f"Preloading {len(warmup_tiles)} warmup + {len(bench_tiles)} benchmark val tiles "
        f"(first {len(parity_tiles)} used for parity)..."
    )
    warmup_imgs = [adapter.load_tile_image(t) for t in warmup_tiles]
    bench_imgs = [adapter.load_tile_image(t) for t in bench_tiles]
    parity_imgs = bench_imgs[:NUM_PARITY]

    # 3. Numerical Parity Verification (5 val tiles)
    print("\nRunning numerical parity verification...")
    pt_cpu = UnetFlakeDetector(BEST_CKPT, device="cpu", use_amp=False)
    onnx_det = OnnxUnetFlakeDetector(ONNX_PATH)
    pt_amp = UnetFlakeDetector(BEST_CKPT, device="cuda", use_amp=True)

    fp32_vs_onnx_rows = []
    amp_vs_onnx_rows = []

    for tile, rgb in zip(parity_tiles, parity_imgs):
        l_cpu = pt_cpu.predict_logits(rgb)
        l_onnx = onnx_det.predict_logits(rgb)
        l_amp = pt_amp.predict_logits(rgb)

        diff_fp32 = np.abs(l_cpu - l_onnx)
        m_cpu = np.argmax(l_cpu, axis=0)
        m_onnx = np.argmax(l_onnx, axis=0)
        agree_fp32 = float(100.0 * np.mean(m_cpu == m_onnx))
        fp32_vs_onnx_rows.append(
            {
                "tile_id": tile.tile_id,
                "max_abs_logit_diff": float(np.max(diff_fp32)),
                "mean_abs_logit_diff": float(np.mean(diff_fp32)),
                "mask_pixel_agreement_pct": agree_fp32,
            }
        )

        diff_amp = np.abs(l_amp - l_onnx)
        m_amp = np.argmax(l_amp, axis=0)
        agree_amp = float(100.0 * np.mean(m_amp == m_onnx))
        amp_vs_onnx_rows.append(
            {
                "tile_id": tile.tile_id,
                "max_abs_logit_diff": float(np.max(diff_amp)),
                "mean_abs_logit_diff": float(np.mean(diff_amp)),
                "mask_pixel_agreement_pct": agree_amp,
            }
        )

    overall_max_fp32 = float(max(r["max_abs_logit_diff"] for r in fp32_vs_onnx_rows))
    overall_mean_fp32 = float(np.mean([r["mean_abs_logit_diff"] for r in fp32_vs_onnx_rows]))
    overall_agree_fp32 = float(np.mean([r["mask_pixel_agreement_pct"] for r in fp32_vs_onnx_rows]))

    overall_max_amp = float(max(r["max_abs_logit_diff"] for r in amp_vs_onnx_rows))
    overall_mean_amp = float(np.mean([r["mean_abs_logit_diff"] for r in amp_vs_onnx_rows]))
    overall_agree_amp = float(np.mean([r["mask_pixel_agreement_pct"] for r in amp_vs_onnx_rows]))

    # Release GPU memory before latency benchmarks
    del pt_amp, pt_cpu
    gc.collect()
    torch.cuda.empty_cache()

    print(
        f"  PyTorch CPU FP32 vs ONNX CPU FP32 : max={overall_max_fp32:.3e} | "
        f"mean={overall_mean_fp32:.3e} | agree={overall_agree_fp32:.5f}%"
    )
    print(
        f"  PyTorch GPU AMP  vs ONNX CPU FP32 : max={overall_max_amp:.3e} | "
        f"mean={overall_mean_amp:.3e} | agree={overall_agree_amp:.5f}%"
    )

    assert overall_max_fp32 < 1e-3, f"FP32 max_abs_logit_diff {overall_max_fp32} >= 1e-3"
    assert overall_mean_fp32 < 1e-5, f"FP32 mean_abs_logit_diff {overall_mean_fp32} >= 1e-5"
    assert overall_agree_fp32 >= 99.99, f"FP32 mask_pixel_agreement {overall_agree_fp32}% < 99.99%"

    # 4. Full-tile latency & VRAM benchmarks (2 warmup + 10 timed tiles)
    benchmarks: dict[str, Any] = {}

    # Runtime 1: PyTorch GPU (AMP FP16)
    print("\nBenchmarking PyTorch GPU (AMP FP16)...")
    det_amp = UnetFlakeDetector(BEST_CKPT, device="cuda", use_amp=True)
    for img in warmup_imgs:
        _ = det_amp.predict_mask(img)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    t_amp: list[float] = []
    for img in bench_imgs:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = det_amp.predict_mask(img)
        torch.cuda.synchronize()
        t_amp.append((time.perf_counter() - t0) * 1000.0)
    amp_alloc_mb = float(torch.cuda.max_memory_allocated() / (1024.0 ** 2))
    amp_resv_mb = float(torch.cuda.max_memory_reserved() / (1024.0 ** 2))
    benchmarks["pytorch_gpu_amp_fp16"] = {
        **_latency_summary(t_amp, maskterial_ref_ms),
        "peak_vram_allocated_mb": round(amp_alloc_mb, 2),
        "peak_vram_reserved_mb": round(amp_resv_mb, 2),
    }
    del det_amp
    gc.collect()
    torch.cuda.empty_cache()

    # Runtime 2: PyTorch GPU (FP32)
    print("Benchmarking PyTorch GPU (FP32)...")
    det_fp32 = UnetFlakeDetector(BEST_CKPT, device="cuda", use_amp=False)
    for img in warmup_imgs:
        _ = det_fp32.predict_mask(img)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    t_fp32: list[float] = []
    for img in bench_imgs:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = det_fp32.predict_mask(img)
        torch.cuda.synchronize()
        t_fp32.append((time.perf_counter() - t0) * 1000.0)
    fp32_alloc_mb = float(torch.cuda.max_memory_allocated() / (1024.0 ** 2))
    fp32_resv_mb = float(torch.cuda.max_memory_reserved() / (1024.0 ** 2))
    benchmarks["pytorch_gpu_fp32"] = {
        **_latency_summary(t_fp32, maskterial_ref_ms),
        "peak_vram_allocated_mb": round(fp32_alloc_mb, 2),
        "peak_vram_reserved_mb": round(fp32_resv_mb, 2),
    }
    del det_fp32
    gc.collect()
    torch.cuda.empty_cache()

    # Runtime 3: ONNX Runtime CPU (CPUExecutionProvider, default threads)
    print("Benchmarking ONNX Runtime CPU (CPUExecutionProvider)...")
    for img in warmup_imgs:
        _ = onnx_det.predict_mask(img)
    t_onnx: list[float] = []
    for img in bench_imgs:
        t0 = time.perf_counter()
        _ = onnx_det.predict_mask(img)
        t_onnx.append((time.perf_counter() - t0) * 1000.0)
    benchmarks["onnxruntime_cpu_fp32"] = {
        **_latency_summary(t_onnx, maskterial_ref_ms),
        "peak_vram_allocated_mb": 0.0,
        "peak_vram_reserved_mb": 0.0,
        "ort_version": str(ort.__version__),
        "providers": onnx_det.providers,
        "intra_op_num_threads": onnx_det.intra_op_num_threads,
        "inter_op_num_threads": onnx_det.inter_op_num_threads,
        "cpu_count": int(os.cpu_count() or 0),
    }

    payload = {
        "seed": SEED,
        "split_used": "Real_GrapheneH/val",
        "warmup_tile_ids": [t.tile_id for t in warmup_tiles],
        "benchmark_tile_ids": [t.tile_id for t in bench_tiles],
        "parity_tile_ids": [t.tile_id for t in parity_tiles],
        "maskterial_reference_latency_ms": round(maskterial_ref_ms, 2),
        "hardware": {
            "gpu_name": torch.cuda.get_device_name(0),
            "torch_version": str(torch.__version__),
            "ort_version": str(ort.__version__),
            "onnx_version": str(onnx.__version__),
            "cpu_count": int(os.cpu_count() or 0),
        },
        "export": export_info,
        "parity": {
            "pytorch_cpu_fp32_vs_onnx_cpu_fp32": {
                "overall_max_abs_logit_diff": overall_max_fp32,
                "overall_mean_abs_logit_diff": overall_mean_fp32,
                "overall_mask_pixel_agreement_pct": overall_agree_fp32,
                "assertions_passed": True,
                "per_tile": fp32_vs_onnx_rows,
            },
            "pytorch_gpu_amp_vs_onnx_cpu_fp32": {
                "overall_max_abs_logit_diff": overall_max_amp,
                "overall_mean_abs_logit_diff": overall_mean_amp,
                "overall_mask_pixel_agreement_pct": overall_agree_amp,
                "per_tile": amp_vs_onnx_rows,
            },
        },
        "benchmarks": benchmarks,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # 5. Print clean summary tables
    sep = "=" * 98
    subsep = "-" * 98
    print(f"\n{sep}")
    print("ONNX EXPORT & NUMERICAL PARITY SUMMARY (Real_GrapheneH/val, 5 tiles)")
    print(sep)
    print(
        f"ONNX file      : {ONNX_PATH.relative_to(REPO_ROOT)} ({export_info['onnx_size_mb']:.2f} MB; "
        f".pth {export_info['checkpoint_size_mb']:.2f} MB; opset {export_info['opset_version']})"
    )
    print(
        f"CPU FP32 Parity: max_diff={overall_max_fp32:.3e} (<1e-3 OK) | "
        f"mean_diff={overall_mean_fp32:.3e} (<1e-5 OK) | "
        f"agreement={overall_agree_fp32:.5f}% (>=99.99% OK)"
    )
    print(
        f"GPU AMP Parity : max_diff={overall_max_amp:.3e} | "
        f"mean_diff={overall_mean_amp:.3e} | "
        f"agreement={overall_agree_amp:.5f}%"
    )
    print(
        f"ORT CPU Config : version={ort.__version__}, providers={onnx_det.providers}, "
        f"intra_threads={onnx_det.intra_op_num_threads} (0=auto), "
        f"inter_threads={onnx_det.inter_op_num_threads} (0=auto), cpu_count={os.cpu_count()}"
    )

    print(f"\n{sep}")
    print("FULL-TILE (1200x1920 -> 1216x1920) LATENCY, SPEEDUP & VRAM BENCHMARK (10 val tiles)")
    print(sep)
    print(
        f"{'Runtime':<24} {'Mean+/-Std ms':>17} {'Median':>9} {'p95':>9} "
        f"{'FPS':>7} {'vs MT':>8} {'Peak VRAM MB':>14}"
    )
    print(subsep)
    print(
        f"{'MaskTerial GPU (ref)':<24} {maskterial_ref_ms:>10.1f} +/-  - "
        f"{'-':>9} {'-':>9} {1000.0/maskterial_ref_ms:>7.2f} {'1.00x':>8} {'5772.9 (7288)':>14}"
    )
    for label, key in [
        ("U-Net GPU (AMP FP16)", "pytorch_gpu_amp_fp16"),
        ("U-Net GPU (FP32)", "pytorch_gpu_fp32"),
        ("U-Net ONNX CPU (FP32)", "onnxruntime_cpu_fp32"),
    ]:
        b = benchmarks[key]
        vram_s = (
            f"{b['peak_vram_allocated_mb']:.1f} ({b['peak_vram_reserved_mb']:.0f})"
            if b["peak_vram_allocated_mb"] > 0
            else "0.0 (CPU)"
        )
        print(
            f"{label:<24} {b['mean_ms']:>8.1f} +/- {b['std_ms']:<5.1f} "
            f"{b['median_ms']:>9.1f} {b['p95_ms']:>9.1f} "
            f"{b['fps']:>7.2f} {b['speedup_vs_maskterial']:>7.2f}x {vram_s:>14}"
        )
    print(sep)
    print(f"Saved ONNX : {ONNX_PATH}")
    print(f"Saved JSON : {OUT_JSON}")


if __name__ == "__main__":
    main()
