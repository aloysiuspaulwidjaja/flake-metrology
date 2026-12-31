"""Reusable lightweight PyTorch & ONNX Runtime U-Net detectors implementing BaseDetector."""

from __future__ import annotations

import contextlib
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.detectors.base import BaseDetector, DetectionResult, semantic_mask_to_instances

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

_MEAN_ARR = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
_STD_ARR = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)


def build_unet_model(
    encoder_name: str = "resnet18",
    encoder_weights: str | None = "imagenet",
    classes: int = 5,
) -> nn.Module:
    """Build a 5-class (0=BG, 1=1L..4=4L) U-Net using segmentation_models_pytorch."""
    return smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=classes,
    )


def preprocess_rgb_to_tensor(rgb_u8: np.ndarray) -> torch.Tensor:
    """Convert RGB uint8 (H, W, 3) to ImageNet-normalized CHW float32 tensor."""
    if rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
        raise ValueError(f"Expected RGB image (H, W, 3), got shape {rgb_u8.shape}")
    img = (rgb_u8.astype(np.float32) / 255.0 - _MEAN_ARR) / _STD_ARR
    return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))


def _preprocess_and_pad_np(rgb_u8: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Convert RGB uint8 (H, W, 3) to normalized, reflect-padded NCHW float32 array."""
    if rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
        raise ValueError(f"Expected RGB image (H, W, 3), got shape {rgb_u8.shape}")
    h, w, _ = rgb_u8.shape
    img = (rgb_u8.astype(np.float32) / 255.0 - _MEAN_ARR) / _STD_ARR
    pad_h = (32 - h % 32) % 32
    pad_w = (32 - w % 32) % 32
    if pad_h > 0 or pad_w > 0:
        img = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
    arr = np.ascontiguousarray(img.transpose(2, 0, 1)[None, ...], dtype=np.float32)
    return arr, h, w


def pad_to_multiple_of_32(x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    """Reflect-pad BCHW tensor so H and W are divisible by 32."""
    _, _, h, w = x.shape
    pad_h = (32 - h % 32) % 32
    pad_w = (32 - w % 32) % 32
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
    return x, h, w


def _softmax_chw(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax along channel axis 0 for CHW float32 logits."""
    shifted = logits - np.max(logits, axis=0, keepdims=True)
    exp = np.exp(shifted)
    return (exp / np.sum(exp, axis=0, keepdims=True)).astype(np.float32)


class UnetFlakeDetector(BaseDetector):
    """Single-shot full-tile PyTorch inference wrapper for a trained U-Net checkpoint."""

    def __init__(
        self,
        checkpoint_path: Path | str,
        device: str | torch.device = "cuda",
        encoder_name: str | None = None,
        classes: int | None = None,
        use_amp: bool = True,
        min_area_px: int = 50,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")

        self._torch_device = torch.device(device)
        self.device: str = self._torch_device.type
        self.use_amp = bool(use_amp and self.device == "cuda")
        self.min_area_px = int(min_area_px)
        if self.device == "cuda":
            self.name = "Unet-GPU-AMP" if self.use_amp else "Unet-GPU-FP32"
        else:
            self.name = "Unet-CPU"

        ckpt: Any = torch.load(
            str(self.checkpoint_path),
            map_location=self._torch_device,
            weights_only=False,
        )

        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
            cfg = ckpt.get("config", {})
            enc = encoder_name or str(cfg.get("encoder_name", "resnet18"))
            n_cls = int(classes if classes is not None else cfg.get("classes", 5))
            self.metadata = {
                k: v for k, v in ckpt.items() if k != "model_state_dict"
            }
        else:
            state_dict = ckpt
            enc = encoder_name or "resnet18"
            n_cls = int(classes if classes is not None else 5)
            self.metadata = {}

        self.encoder_name = enc
        self.classes = n_cls
        self.model: nn.Module | None = build_unet_model(
            encoder_name=enc, encoder_weights=None, classes=n_cls
        ).to(self._torch_device)
        self.model.load_state_dict(state_dict)
        self.model.eval()

    @torch.inference_mode()
    def predict_logits(self, rgb_u8: np.ndarray) -> np.ndarray:
        """Run single-shot full-tile inference and return cropped float32 logits [C, H, W]."""
        if self.model is None:
            raise RuntimeError("UnetFlakeDetector has been closed.")
        inp = preprocess_rgb_to_tensor(rgb_u8).unsqueeze(0).to(self._torch_device, non_blocking=True)
        inp_pad, orig_h, orig_w = pad_to_multiple_of_32(inp)

        amp_ctx = (
            torch.amp.autocast("cuda")
            if self.use_amp
            else contextlib.nullcontext()
        )
        with amp_ctx:
            logits = self.model(inp_pad)

        return logits[0, :, :orig_h, :orig_w].float().cpu().numpy().astype(np.float32)

    @torch.inference_mode()
    def predict_mask(self, rgb_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Run single-shot full-tile inference on RGB uint8 (H, W, 3).

        Returns:
            pred_mask_u8: uint8 semantic mask [H, W] with values in 0..(classes-1)
            probs_f32:    float32 softmax probabilities [classes, H, W]
        """
        if self.model is None:
            raise RuntimeError("UnetFlakeDetector has been closed.")
        inp = preprocess_rgb_to_tensor(rgb_u8).unsqueeze(0).to(self._torch_device, non_blocking=True)
        inp_pad, orig_h, orig_w = pad_to_multiple_of_32(inp)

        amp_ctx = (
            torch.amp.autocast("cuda")
            if self.use_amp
            else contextlib.nullcontext()
        )
        with amp_ctx:
            logits = self.model(inp_pad)

        logits = logits[:, :, :orig_h, :orig_w].float()
        probs_f32 = torch.softmax(logits, dim=1)[0].cpu().numpy().astype(np.float32)
        pred_mask_u8 = np.argmax(probs_f32, axis=0).astype(np.uint8)
        return pred_mask_u8, probs_f32

    def predict(self, rgb_u8: np.ndarray) -> DetectionResult:
        """Unified BaseDetector inference returning DetectionResult."""
        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        pred_mask_u8, probs_f32 = self.predict_mask(rgb_u8)
        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        latency_ms = float((time.perf_counter() - t0) * 1000.0)

        instances = semantic_mask_to_instances(
            pred_mask_u8, probs=probs_f32, min_area_px=self.min_area_px
        )
        return DetectionResult(
            detector_name=self.name,
            semantic_mask=pred_mask_u8,
            instances=instances,
            latency_ms=latency_ms,
            probs=probs_f32,
            metadata={"encoder_name": self.encoder_name, "use_amp": self.use_amp},
        )

    def close(self) -> None:
        self.model = None
        super().close()


class OnnxUnetFlakeDetector(BaseDetector):
    """Single-shot full-tile CPU inference wrapper using ONNX Runtime."""

    def __init__(
        self,
        onnx_path: Path | str,
        intra_op_num_threads: int | None = None,
        inter_op_num_threads: int | None = None,
        min_area_px: int = 50,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {self.onnx_path}")

        self.name = "Unet-ONNX-CPU"
        self.device = "cpu"
        self.min_area_px = int(min_area_px)

        sess_opts = ort.SessionOptions()
        if intra_op_num_threads is not None:
            sess_opts.intra_op_num_threads = int(intra_op_num_threads)
        if inter_op_num_threads is not None:
            sess_opts.inter_op_num_threads = int(inter_op_num_threads)

        self.session: ort.InferenceSession | None = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.providers = list(self.session.get_providers())
        self.intra_op_num_threads = int(sess_opts.intra_op_num_threads)
        self.inter_op_num_threads = int(sess_opts.inter_op_num_threads)

    def predict_logits(self, rgb_u8: np.ndarray) -> np.ndarray:
        """Run ONNX CPU inference and return cropped float32 logits [C, H, W]."""
        if self.session is None:
            raise RuntimeError("OnnxUnetFlakeDetector has been closed.")
        inp, orig_h, orig_w = _preprocess_and_pad_np(rgb_u8)
        logits = self.session.run([self.output_name], {self.input_name: inp})[0]
        return np.ascontiguousarray(logits[0, :, :orig_h, :orig_w], dtype=np.float32)

    def predict_mask(self, rgb_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Run ONNX CPU inference on RGB uint8 (H, W, 3).

        Returns:
            pred_mask_u8: uint8 semantic mask [H, W] with values in 0..(classes-1)
            probs_f32:    float32 softmax probabilities [classes, H, W]
        """
        logits = self.predict_logits(rgb_u8)
        probs_f32 = _softmax_chw(logits)
        pred_mask_u8 = np.argmax(probs_f32, axis=0).astype(np.uint8)
        return pred_mask_u8, probs_f32

    def predict(self, rgb_u8: np.ndarray) -> DetectionResult:
        """Unified BaseDetector inference returning DetectionResult."""
        t0 = time.perf_counter()
        pred_mask_u8, probs_f32 = self.predict_mask(rgb_u8)
        latency_ms = float((time.perf_counter() - t0) * 1000.0)

        instances = semantic_mask_to_instances(
            pred_mask_u8, probs=probs_f32, min_area_px=self.min_area_px
        )
        return DetectionResult(
            detector_name=self.name,
            semantic_mask=pred_mask_u8,
            instances=instances,
            latency_ms=latency_ms,
            probs=probs_f32,
            metadata={"providers": self.providers},
        )

    def close(self) -> None:
        self.session = None
        super().close()
