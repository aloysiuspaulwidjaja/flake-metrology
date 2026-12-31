"""Unified end-to-end 2D-material optical metrology CLI (Layers 1 -> 2A -> 2B -> 3A -> 3B -> 4 -> 5).

Examples:
    # GPU MaskTerial on curated Real_GrapheneH tiles
    .\\.venv\\Scripts\\python.exe scripts/run_pipeline.py \\
        --input-dir data/raw/graphene/Real_GrapheneH/test_images \\
        --detector maskterial \\
        --tile-stems 167ba62c-356d-41c2-92e4-c17746b5250b,7ffd8358-dbfa-4802-9586-d2e11437c8ab \\
        --out-dir results/pipeline_demo

    # Pure CPU portability (0 MB VRAM, ONNX Runtime)
    .\\.venv\\Scripts\\python.exe scripts/run_pipeline.py \\
        --input-dir data/raw/graphene/Real_GrapheneH/test_images \\
        --detector unet_onnx --max-tiles 2 \\
        --out-dir results/pipeline_demo_cpu
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import shlex
import sys
import tempfile
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import numpy as np
import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.analytics import ActiveVerificationQueue, VerificationCandidate
from src.detectors import (
    BaseDetector,
    DetectionResult,
    GMMFlakeDetector,
    MaskTerialDetector,
    OnnxUnetFlakeDetector,
    UnetFlakeDetector,
    semantic_mask_to_instances,
)
from src.metrology import (
    NOMINAL_PIXEL_SIZE_UM,
    DeviceSpec,
    analyze_tile_metrology,
    detect_bulk_obstacle_mask,
    extract_constellation,
    render_finder_card,
)
from src.preflight import OpticalPreflightGate
from src.reporting import generate_chip_report_html
from src.terrace import SubFlakeTerraceDecomposer

SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
# Leakage-free median substrate RGB computed strictly on 372 Real_GrapheneH/train tiles (Day 9)
REF_BG_RGB_GRAPHENE_H = np.array([114.51296997, 105.30352783, 163.24285889], dtype=np.float32)

UNET_PT_PATH = REPO_ROOT / "weights" / "unet" / "best.pth"
UNET_ONNX_PATH = REPO_ROOT / "weights" / "unet" / "unet_graphene.onnx"
TERRACE_PROFILE_GRAPHENE = REPO_ROOT / "weights" / "terrace" / "terrace_profile_graphene_h.json"
GMM_GRAPHENE_PATH = REPO_ROOT / "weights" / "gmm" / "gmm_graphene_h.json"
GMM_HBN_PATH = REPO_ROOT / "weights" / "gmm" / "gmm_hbn_thin.json"
HBN_SEG_ROOT = REPO_ROOT / "weights" / "maskterial" / "SEG_M2F_hBN_Thin"
HBN_CLS_ROOT = REPO_ROOT / "weights" / "maskterial" / "CLS_AMM_hBN_Thin"
PP_L2_ROOT = REPO_ROOT / "weights" / "maskterial" / "PP_L2_material_agnostic"


class _MaskTerialHbnDetector(BaseDetector):
    """Zero-src-edit wrapper loading MaskTerial hBN weights (CLS_AMM_hBN_Thin as GMM head)."""

    def __init__(self, device: str = "cuda", min_area_px: int = 50) -> None:
        from maskterial import MaskTerial, load_models

        self.name = "MaskTerial-hBN"
        self.device = torch.device(device).type
        self.min_area_px = int(min_area_px)
        self.seg_model, self.cls_model, self.pp_model = load_models(
            seg_model_type="M2F",
            seg_model_root=str(HBN_SEG_ROOT),
            cls_model_type="GMM",
            cls_model_root=str(HBN_CLS_ROOT),
            pp_model_type="L2",
            pp_model_root=str(PP_L2_ROOT),
            device=device,
        )
        self.model: Any = MaskTerial(
            segmentation_model=self.seg_model,
            classification_model=self.cls_model,
            postprocessing_model=self.pp_model,
            score_threshold=0.3,
            min_class_occupancy=0.5,
            size_threshold=200,
            device=device,
        )
        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()

    @torch.inference_mode()
    def predict(self, rgb_u8: np.ndarray) -> DetectionResult:
        bgr_u8 = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        flakes = self.model.predict(bgr_u8)
        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        latency_ms = float((time.perf_counter() - t0) * 1000.0)

        h, w, _ = rgb_u8.shape
        lmap = {"1": 1, "2": 2, "3": 3}
        mapped: list[tuple[float, int, Any]] = []
        for fl in flakes:
            cid = lmap.get(str(fl.thickness).strip())
            if cid is None:
                continue
            conf = float(np.clip(1.0 - float(fl.false_positive_probability), 0.0, 1.0))
            mapped.append((conf, cid, fl))
        mapped.sort(key=lambda item: item[0])

        sem = np.zeros((h, w), dtype=np.uint8)
        conf_map = np.zeros((h, w), dtype=np.float32)
        for conf, cid, fl in mapped:
            fm = fl.mask
            if isinstance(fm, torch.Tensor):
                fm = fm.cpu().numpy()
            reg = np.asarray(fm, dtype=bool)
            sem[reg] = np.uint8(cid)
            conf_map[reg] = conf

        instances = semantic_mask_to_instances(sem, conf_map=conf_map, min_area_px=self.min_area_px)
        return DetectionResult(
            detector_name=self.name,
            semantic_mask=sem,
            instances=instances,
            latency_ms=latency_ms,
            probs=None,
            metadata={"material": "hbn", "cls_model_type": "GMM"},
        )

    def close(self) -> None:
        self.model = None
        self.seg_model = None
        self.cls_model = None
        self.pp_model = None
        super().close()


def _flat_field_normalize(rgb_u8: np.ndarray, bg_plane: np.ndarray) -> np.ndarray:
    norm = (rgb_u8.astype(np.float32) / np.maximum(bg_plane.astype(np.float32), 1.0)) * REF_BG_RGB_GRAPHENE_H.reshape(1, 1, 3)
    return np.clip(norm, 0.0, 255.0).astype(np.uint8)


def _load_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _discover_tiles(
    input_dir: Path, max_tiles: int | None, tile_stems: str | None
) -> list[Path]:
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    all_imgs = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS)
    if tile_stems:
        wanted = [s.strip() for s in tile_stems.split(",") if s.strip()]
        by_stem = {p.stem: p for p in all_imgs}
        missing = [s for s in wanted if s not in by_stem]
        if missing:
            raise FileNotFoundError(f"Requested tile stems not found in {input_dir}: {missing}")
        selected = [by_stem[s] for s in wanted]
    else:
        selected = all_imgs
    if max_tiles is not None and max_tiles > 0:
        selected = selected[: int(max_tiles)]
    if not selected:
        raise ValueError(f"No supported image tiles ({sorted(SUPPORTED_EXTS)}) found in {input_dir}")
    return selected


def _build_detector(detector_key: str, material: str) -> BaseDetector:
    if material == "hbn":
        if detector_key == "maskterial":
            return _MaskTerialHbnDetector(device="cuda")
        if detector_key == "gmm":
            return GMMFlakeDetector.load(GMM_HBN_PATH, fp_model_path=None)
        raise ValueError(
            f"Detector '{detector_key}' does not have pretrained hBN weights locally. "
            "Use --detector maskterial or --detector gmm with --material hbn."
        )

    if detector_key == "unet_onnx":
        return OnnxUnetFlakeDetector(UNET_ONNX_PATH)
    if detector_key == "unet_gpu":
        return UnetFlakeDetector(UNET_PT_PATH, device="cuda", use_amp=True)
    if detector_key == "maskterial":
        return MaskTerialDetector(device="cuda")
    if detector_key == "gmm":
        return GMMFlakeDetector.load(GMM_GRAPHENE_PATH)
    raise ValueError(f"Unknown detector: {detector_key}")


def _build_hbn_queue_profile_file() -> Path:
    """Create a temporary RGB signed-contrast profile JSON from CLS_AMM_hBN_Thin/contrast_dict.json."""
    cdict = json.loads((HBN_CLS_ROOT / "contrast_dict.json").read_text(encoding="utf-8"))
    c1 = cdict["1"]
    # 2DMatGMM/MaskTerial contrast is (img/bg - 1) in BGR; Layer 1 signed contrast is (bg - img)/bg in RGB
    mean_rgb = [-float(c1["contrast"]["r"]), -float(c1["contrast"]["g"]), -float(c1["contrast"]["b"])]
    cov_bgr = np.asarray(c1["covariance_matrix"], dtype=np.float64)
    # Permute BGR (0,1,2) -> RGB (2,1,0); sign flip cancels in covariance
    perm = [2, 1, 0]
    cov_rgb = cov_bgr[np.ix_(perm, perm)] + 1e-6 * np.eye(3)
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix="_hbn_profile.json", delete=False, encoding="utf-8")
    json.dump({"mean_rgb": mean_rgb, "cov_rgb": cov_rgb.tolist()}, tmp)
    tmp.close()
    return Path(tmp.name)


def _match_comp_contrast(
    rep_centroid: tuple[float, float],
    rep_area_px: int,
    clean_comps: list[Any] | None,
    cmap: np.ndarray,
    comp_bool: np.ndarray,
) -> tuple[float, float, float]:
    if clean_comps:
        cx, cy = rep_centroid
        for c in clean_comps:
            if abs(c.centroid_xy[0] - cx) <= 2.5 and abs(c.centroid_xy[1] - cy) <= 2.5 and c.area_px == rep_area_px:
                return tuple(float(v) for v in c.mean_contrast_rgb)  # type: ignore[return-value]
    pts = cmap[comp_bool].astype(np.float64)
    if pts.shape[0] == 0:
        return (0.0, 0.0, 0.0)
    return tuple(float(v) for v in np.mean(pts, axis=0).tolist())  # type: ignore[return-value]


def _write_csv(rows: list[dict[str, Any]], out_path: Path, default_cols: list[str]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0].keys()) if rows else default_cols
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="End-to-end 2D-material optical metrology CLI (Layers 1->5).")
    p.add_argument("--input-dir", type=Path, required=True, help="Directory containing .png/.jpg optical tiles.")
    p.add_argument("--max-tiles", type=int, default=None, help="Maximum number of tiles to scan.")
    p.add_argument("--tile-stems", type=str, default=None, help="Comma-separated filename stems to process.")
    p.add_argument("--detector", choices=["unet_onnx", "unet_gpu", "maskterial", "gmm"], default="unet_onnx")
    p.add_argument("--material", choices=["graphene", "hbn"], default="graphene")
    p.add_argument("--pixel-size-um", type=float, default=None, help="Physical pixel scale (um/px); default nominal 0.25.")
    p.add_argument("--layer1-norm", action=argparse.BooleanOptionalAction, default=False, help="Enable flat-field normalization to GrapheneH ref_bg_rgb.")
    p.add_argument("--layer2b", action=argparse.BooleanOptionalAction, default=None, help="Enable Layer 2B terrace decomposition (default ON for graphene, OFF for hbn).")
    p.add_argument("--top-k-cards", type=int, default=5, help="Number of 3-zoom Constellation Finder Cards to render.")
    p.add_argument("--queue-budget", type=int, default=15, help="Hybrid active Raman/AFM verification queue budget.")
    p.add_argument("--min-beam-length-um", type=float, default=4.0)
    p.add_argument("--min-beam-width-um", type=float, default=1.5)
    p.add_argument("--min-corbino-diameter-um", type=float, default=4.0)
    p.add_argument("--min-bulk-clearance-um", type=float, default=2.0)
    p.add_argument("--out-dir", type=Path, default=Path("results/pipeline_demo"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t_total = time.perf_counter()

    out_dir: Path = args.out_dir.resolve()
    cards_dir = out_dir / "finder_cards"
    out_dir.mkdir(parents=True, exist_ok=True)
    cards_dir.mkdir(parents=True, exist_ok=True)

    if args.pixel_size_um is None:
        pixel_size_um = NOMINAL_PIXEL_SIZE_UM
        pixel_size_source = "nominal_0.25um_px"
    else:
        pixel_size_um = float(args.pixel_size_um)
        pixel_size_source = "cli_specified"

    layer2b_enabled = (args.material == "graphene") if args.layer2b is None else bool(args.layer2b)
    if args.material == "hbn" and layer2b_enabled:
        print("[note] Layer 2B profile is graphene-calibrated; consider --no-layer2b for hBN.")

    spec = DeviceSpec(
        min_beam_length_um=float(args.min_beam_length_um),
        min_beam_width_um=float(args.min_beam_width_um),
        min_corbino_diameter_um=float(args.min_corbino_diameter_um),
        min_bulk_clearance_um=float(args.min_bulk_clearance_um),
    )

    tile_paths = _discover_tiles(args.input_dir, args.max_tiles, args.tile_stems)
    print(
        f"Running pipeline: {len(tile_paths)} tiles | material={args.material} | detector={args.detector} | "
        f"L1_norm={args.layer1_norm} | L2B={layer2b_enabled} | scale={pixel_size_um:.3f} um/px ({pixel_size_source})"
    )

    gate = OpticalPreflightGate()
    decomposer = (
        SubFlakeTerraceDecomposer.from_profile_path(TERRACE_PROFILE_GRAPHENE, preflight_gate=gate)
        if layer2b_enabled and TERRACE_PROFILE_GRAPHENE.is_file()
        else None
    )

    tmp_profile_path: Path | None = None
    if args.material == "hbn":
        tmp_profile_path = _build_hbn_queue_profile_file()
        queue = ActiveVerificationQueue(profile_path=tmp_profile_path, pixel_size_source=pixel_size_source)
    else:
        queue = ActiveVerificationQueue(profile_path=TERRACE_PROFILE_GRAPHENE, pixel_size_source=pixel_size_source)

    catalog_rows: list[dict[str, Any]] = []
    verif_candidates: list[VerificationCandidate] = []
    # Store lightweight metadata needed to render Top-K Finder Cards
    render_pool: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    det_name_actual = args.detector

    detector = _build_detector(args.detector, args.material)
    try:
        det_name_actual = detector.name
        if detector.device == "cuda" and torch.cuda.is_available():
            _ = detector.predict(_load_rgb(tile_paths[0]))
            torch.cuda.reset_peak_memory_stats()

        for tp in tqdm(tile_paths, desc=f"Pipeline [{det_name_actual}]"):
            tile_id = tp.stem
            rgb = _load_rgb(tp)
            h, w = rgb.shape[:2]

            # Layer 1: Optical pre-flight QC (+ optional flat-field normalization)
            pf = gate.run(rgb)
            rgb_for_det = _flat_field_normalize(rgb, pf.bg_plane) if args.layer1_norm else rgb

            # Layer 2A: Detection
            det_res = detector.predict(rgb_for_det)
            latencies_ms.append(float(det_res.latency_ms))

            # Layer 2B: Sub-flake terrace & cleanliness decomposition
            if decomposer is not None:
                decomp = decomposer.decompose(rgb, det_res.semantic_mask, preflight_result=pf)
                refined_mask = decomp.refined_mask
                clean_comps = decomp.clean_1L_components
            else:
                refined_mask = det_res.semantic_mask
                clean_comps = None

            mono_bin = (refined_mask == 1).astype(np.uint8)
            if not np.any(mono_bin):
                continue

            # Layer 3A: Inscribed clean device geometry & clearances
            bulk_mask = detect_bulk_obstacle_mask(rgb, pf, refined_mask, min_obstacle_area_px=50)
            reports = analyze_tile_metrology(
                tile_id=tile_id,
                rgb_u8=rgb,
                clean_1L_components=clean_comps,
                refined_mask_u8=refined_mask,
                preflight_result=pf,
                pixel_size_um=pixel_size_um,
                spec=spec,
                min_area_px=50,
                precomputed_obstacle_mask=bulk_mask,
            )
            if not reports:
                continue

            n_lbl, labels, _stats, _cents = cv2.connectedComponentsWithStats(mono_bin, connectivity=8)
            for rep in reports:
                # Layer 3B: Marker-free bulk-landmark constellation (K>=3 rule)
                const = extract_constellation(rep, bulk_mask, pixel_size_um=pixel_size_um)
                k_lm = len(const.landmarks)
                reloc_ok = bool(k_lm >= 3)

                cx_i = int(round(np.clip(rep.centroid_xy[0], 0, w - 1)))
                cy_i = int(round(np.clip(rep.centroid_xy[1], 0, h - 1)))
                lbl = int(labels[cy_i, cx_i])
                if lbl == 0:
                    bx0, by0, bx1, by1 = rep.bbox_xyxy
                    nz = labels[by0:by1, bx0:bx1]
                    nz = nz[nz > 0]
                    lbl = int(np.unique(nz, return_counts=True)[0][np.argmax(np.unique(nz, return_counts=True)[1])]) if nz.size else 0
                comp_bool = (labels == lbl) if lbl > 0 else np.zeros((h, w), dtype=bool)
                mean_c_rgb = _match_comp_contrast(rep.centroid_xy, rep.area_px, clean_comps, pf.contrast_map, comp_bool)
                mh_dist = queue.compute_mahalanobis_1L(mean_c_rgb)
                # Single-detector CLI mode: no second GPU model loaded -> disagreement = 0.0
                unc = queue.compute_uncertainty(mh_dist, 0.0)

                verif_candidates.append(
                    VerificationCandidate(
                        tile_id=tile_id,
                        flake_id=int(rep.flake_id),
                        usability_score=float(rep.usability_score),
                        cleanliness_score=float(rep.cleanliness_score),
                        beam_area_um2=float(rep.inscribed_beam.area_um2),
                        corbino_diameter_um=float(rep.inscribed_circle.diameter_um),
                        is_device_usable=bool(rep.is_device_usable),
                        k_landmarks=int(k_lm),
                        relocalization_ready=reloc_ok,
                        mahalanobis_1L_dist=float(mh_dist),
                        detector_disagreement=0.0,
                        uncertainty_score=float(unc),
                        gt_1L_purity=-1.0,
                        gt_bleed_ratio=-1.0,
                    )
                )

                catalog_rows.append(
                    {
                        "tile_id": tile_id,
                        "flake_id": int(rep.flake_id),
                        "area_px": int(rep.area_px),
                        "area_um2": float(rep.area_um2),
                        "usability_score": float(rep.usability_score),
                        "cleanliness_score": float(rep.cleanliness_score),
                        "beam_length_um": float(rep.inscribed_beam.length_um),
                        "beam_width_um": float(rep.inscribed_beam.width_um),
                        "beam_area_um2": float(rep.inscribed_beam.area_um2),
                        "corbino_diameter_um": float(rep.inscribed_circle.diameter_um),
                        "bulk_clearance_um": float(rep.bulk_clearance_um),
                        "terrace_clearance_um": float(rep.terrace_clearance_um),
                        "k_landmarks": int(k_lm),
                        "relocalization_ready": reloc_ok,
                        "is_device_usable": bool(rep.is_device_usable),
                        "mahalanobis_1L_dist": float(mh_dist),
                        "detector_disagreement": 0.0,
                        "uncertainty_score": float(unc),
                        "pixel_size_um": float(pixel_size_um),
                        "pixel_size_source": pixel_size_source,
                    }
                )
                render_pool.append(
                    {
                        "tile_path": tp,
                        "report": rep,
                        "constellation": const,
                        "refined_mask": refined_mask,
                        "bulk_mask": bulk_mask,
                        "sort_key": (
                            bool(rep.is_device_usable),
                            reloc_ok,
                            float(rep.usability_score),
                            float(rep.inscribed_beam.area_um2),
                        ),
                    }
                )

        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated() / (1024 ** 2))
            if detector.device == "cuda" and torch.cuda.is_available()
            else 0.0
        )
    finally:
        detector.close()
        del detector
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if tmp_profile_path is not None and tmp_profile_path.is_file():
            try:
                tmp_profile_path.unlink()
            except OSError:
                pass

    # Layer 4: Active Verification Queue ranking (single-detector Mahalanobis uncertainty)
    selected_queue = queue.select(
        verif_candidates, budget=min(int(args.queue_budget), len(verif_candidates)), policy="hybrid_active"
    )
    cat_by_key = {(r["tile_id"], int(r["flake_id"])): r for r in catalog_rows}
    queue_rows: list[dict[str, Any]] = []
    for c in selected_queue:
        base_r = cat_by_key.get((c.tile_id, int(c.flake_id)), {})
        queue_rows.append(
            {
                "priority_rank": int(c.priority_rank),
                "queue_role": c.queue_role,
                "tile_id": c.tile_id,
                "flake_id": int(c.flake_id),
                "usability_score": float(c.usability_score),
                "cleanliness_score": float(c.cleanliness_score),
                "beam_length_um": base_r.get("beam_length_um", 0.0),
                "beam_width_um": base_r.get("beam_width_um", 0.0),
                "beam_area_um2": float(c.beam_area_um2),
                "corbino_diameter_um": float(c.corbino_diameter_um),
                "bulk_clearance_um": base_r.get("bulk_clearance_um", 0.0),
                "k_landmarks": int(c.k_landmarks),
                "relocalization_ready": bool(c.relocalization_ready),
                "is_device_usable": bool(c.is_device_usable),
                "mahalanobis_1L_dist": float(c.mahalanobis_1L_dist),
                "detector_disagreement": float(c.detector_disagreement),
                "uncertainty_score": float(c.uncertainty_score),
                "pixel_size_source": pixel_size_source,
            }
        )

    # Render Top-K 3-Zoom Constellation Finder Cards
    render_pool.sort(key=lambda item: item["sort_key"], reverse=True)
    card_entries: list[dict[str, Any]] = []
    for rank, item in enumerate(render_pool[: max(0, int(args.top_k_cards))], start=1):
        rep = item["report"]
        const = item["constellation"]
        rgb_img = _load_rgb(item["tile_path"])
        card_path = cards_dir / f"card_rank{rank:02d}_{rep.tile_id[:10]}_f{rep.flake_id}.png"
        render_finder_card(
            rgb_u8=rgb_img,
            refined_mask_u8=item["refined_mask"],
            bulk_obstacle_mask_u8=item["bulk_mask"],
            flake_report=rep,
            constellation=const,
            output_path=card_path,
            pixel_size_um=pixel_size_um,
            pixel_size_source=pixel_size_source,
            rank_label=f"Rank #{rank}",
        )
        card_entries.append(
            {
                "path": card_path,
                "caption": (
                    f"Rank #{rank} — {rep.tile_id[:12]}.. Flake #{rep.flake_id} | "
                    f"Usability {rep.usability_score:.1f} | Beam {rep.inscribed_beam.length_um:.1f}x{rep.inscribed_beam.width_um:.1f} um | "
                    f"Corbino D={rep.inscribed_circle.diameter_um:.1f} um | K={len(const.landmarks)}"
                ),
            }
        )

    # Export CSVs
    catalog_csv = out_dir / "flake_catalog.csv"
    queue_csv = out_dir / "raman_verification_queue.csv"
    _write_csv(
        catalog_rows,
        catalog_csv,
        ["tile_id", "flake_id", "usability_score", "is_device_usable", "pixel_size_source"],
    )
    _write_csv(
        queue_rows,
        queue_csv,
        ["priority_rank", "queue_role", "tile_id", "flake_id", "usability_score", "pixel_size_source"],
    )

    # Layer 5: Self-contained offline static HTML chip report
    summary_kpis = {
        "tiles_scanned": len(tile_paths),
        "detector": det_name_actual,
        "material": args.material,
        "layer1_norm": bool(args.layer1_norm),
        "layer2b_enabled": bool(decomposer is not None),
        "total_1L_flakes": len(catalog_rows),
        "usable_1L_flakes": sum(1 for r in catalog_rows if r["is_device_usable"]),
        "k3_reloc_ready_count": sum(1 for r in catalog_rows if r["relocalization_ready"]),
        "pixel_size_um": float(pixel_size_um),
        "pixel_size_source": pixel_size_source,
        "mean_latency_ms": float(np.mean(latencies_ms)) if latencies_ms else 0.0,
        "peak_vram_alloc_mb": peak_vram_mb,
    }
    cli_cmd = " ".join(shlex.quote(a) for a in sys.argv)
    provenance = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "cli_command": cli_cmd,
        "config_summary": (
            f"material={args.material}, detector={det_name_actual}, "
            f"layer1_norm={args.layer1_norm}, layer2b={decomposer is not None}, "
            f"pixel_size_um={pixel_size_um} ({pixel_size_source}), queue_mode=single_detector_mahalanobis"
        ),
        "device_spec": json.dumps(asdict(spec)),
        "note": "Offline self-contained HTML report with base64-embedded Finder Cards and zero external CDNs.",
    }
    html_path = out_dir / "chip_report.html"
    generate_chip_report_html(
        output_path=html_path,
        summary_kpis=summary_kpis,
        candidates=queue_rows if queue_rows else catalog_rows,
        finder_card_paths=card_entries,
        provenance=provenance,
    )

    summary_json = out_dir / "summary.json"
    summary_payload = {
        "kpis": summary_kpis,
        "provenance": provenance,
        "total_wall_s": float(time.perf_counter() - t_total),
        "outputs": {
            "flake_catalog_csv": str(catalog_csv),
            "raman_verification_queue_csv": str(queue_csv),
            "chip_report_html": str(html_path),
            "finder_cards": [str(e["path"]) for e in card_entries],
        },
        "top_queue": queue_rows,
    }
    summary_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print(
        f"Done in {summary_payload['total_wall_s']:.1f}s | "
        f"1L={summary_kpis['total_1L_flakes']} (usable={summary_kpis['usable_1L_flakes']}, K>=3={summary_kpis['k3_reloc_ready_count']}) | "
        f"cards={len(card_entries)} | peak_vram={peak_vram_mb:.1f} MB"
    )
    print(f"  HTML report: {html_path}")
    print(f"  Summary JSON: {summary_json}")


if __name__ == "__main__":
    main()
