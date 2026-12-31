"""Unified BaseDetector wrapper for pretrained MaskTerial (M2F + AMM + L2)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from maskterial import MaskTerial, load_models

from src.detectors.base import BaseDetector, DetectionResult, semantic_mask_to_instances

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SEG_ROOT = REPO_ROOT / "weights" / "maskterial" / "SEG_M2F_GrapheneH"
DEFAULT_CLS_ROOT = REPO_ROOT / "weights" / "maskterial" / "CLS_AMM_GrapheneH"
DEFAULT_PP_ROOT = REPO_ROOT / "weights" / "maskterial" / "PP_L2_material_agnostic"

THICKNESS_TO_CLASS_ID: dict[str, int] = {"1": 1, "2": 2, "3": 3, "4": 4}


class MaskTerialDetector(BaseDetector):
    """MaskTerial GPU detector enforcing the RGB->BGR boundary conversion and 1..4 mapping."""

    def __init__(
        self,
        seg_root: Path | str = DEFAULT_SEG_ROOT,
        cls_root: Path | str = DEFAULT_CLS_ROOT,
        pp_root: Path | str = DEFAULT_PP_ROOT,
        device: str = "cuda",
        score_threshold: float = 0.3,
        min_class_occupancy: float = 0.5,
        size_threshold: int = 200,
        min_area_px: int = 50,
    ) -> None:
        self.name = "MaskTerial"
        self.device = torch.device(device).type
        self.min_area_px = int(min_area_px)

        self.seg_model, self.cls_model, self.pp_model = load_models(
            seg_model_type="M2F",
            seg_model_root=str(seg_root),
            cls_model_type="AMM",
            cls_model_root=str(cls_root),
            pp_model_type="L2",
            pp_model_root=str(pp_root),
            device=device,
        )
        self.model: MaskTerial | None = MaskTerial(
            segmentation_model=self.seg_model,
            classification_model=self.cls_model,
            postprocessing_model=self.pp_model,
            score_threshold=score_threshold,
            min_class_occupancy=min_class_occupancy,
            size_threshold=size_threshold,
            device=device,
        )
        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()

    @torch.inference_mode()
    def predict(self, rgb_u8: np.ndarray) -> DetectionResult:
        if self.model is None:
            raise RuntimeError("MaskTerialDetector has been closed.")
        if rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
            raise ValueError(f"Expected RGB image (H, W, 3), got shape {rgb_u8.shape}")

        h, w, _ = rgb_u8.shape
        # Verified MaskTerial contract: BGR uint8 input
        bgr_u8 = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)

        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        flakes = self.model.predict(bgr_u8)
        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        latency_ms = float((time.perf_counter() - t0) * 1000.0)

        # Sort ascending confidence so higher-confidence flakes win overlapping pixels
        mapped: list[tuple[float, int, Any]] = []
        unexpected: list[str] = []
        for fl in flakes:
            raw_lbl = str(fl.thickness).strip()
            cid = THICKNESS_TO_CLASS_ID.get(raw_lbl)
            if cid is None:
                unexpected.append(raw_lbl)
                continue
            conf = float(np.clip(1.0 - float(fl.false_positive_probability), 0.0, 1.0))
            mapped.append((conf, cid, fl))
        mapped.sort(key=lambda item: item[0])

        semantic_mask = np.zeros((h, w), dtype=np.uint8)
        conf_map = np.zeros((h, w), dtype=np.float32)
        for conf, cid, fl in mapped:
            fl_mask = fl.mask
            if isinstance(fl_mask, torch.Tensor):
                fl_mask = fl_mask.cpu().numpy()
            bool_mask = fl_mask.astype(bool)
            semantic_mask[bool_mask] = np.uint8(cid)
            conf_map[bool_mask] = conf

        instances = semantic_mask_to_instances(
            semantic_mask, conf_map=conf_map, min_area_px=self.min_area_px
        )
        return DetectionResult(
            detector_name=self.name,
            semantic_mask=semantic_mask,
            instances=instances,
            latency_ms=latency_ms,
            probs=None,
            metadata={
                "raw_flake_count": len(flakes),
                "unexpected_labels": sorted(set(unexpected)),
            },
        )

    def close(self) -> None:
        self.model = None
        self.seg_model = None
        self.cls_model = None
        self.pp_model = None
        super().close()
