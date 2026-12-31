"""Reusable lightweight PyTorch U-Net detector for 5-class 2D-material segmentation."""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F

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


def pad_to_multiple_of_32(x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    """Reflect-pad BCHW tensor so H and W are divisible by 32."""
    _, _, h, w = x.shape
    pad_h = (32 - h % 32) % 32
    pad_w = (32 - w % 32) % 32
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
    return x, h, w


class UnetFlakeDetector:
    """Single-shot full-tile inference wrapper for a trained U-Net checkpoint."""

    def __init__(
        self,
        checkpoint_path: Path | str,
        device: str | torch.device = "cuda",
        encoder_name: str | None = None,
        classes: int | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")

        self.device = torch.device(device)
        ckpt: Any = torch.load(
            str(self.checkpoint_path),
            map_location=self.device,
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
        self.model = build_unet_model(
            encoder_name=enc, encoder_weights=None, classes=n_cls
        ).to(self.device)
        self.model.load_state_dict(state_dict)
        self.model.eval()

    @torch.inference_mode()
    def predict_mask(self, rgb_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Run single-shot full-tile inference on RGB uint8 (H, W, 3).

        Returns:
            pred_mask_u8: uint8 semantic mask [H, W] with values in 0..(classes-1)
            probs_f32:    float32 softmax probabilities [classes, H, W]
        """
        inp = preprocess_rgb_to_tensor(rgb_u8).unsqueeze(0).to(self.device, non_blocking=True)
        inp_pad, orig_h, orig_w = pad_to_multiple_of_32(inp)

        amp_ctx = (
            torch.amp.autocast("cuda")
            if self.device.type == "cuda"
            else contextlib.nullcontext()
        )
        with amp_ctx:
            logits = self.model(inp_pad)

        logits = logits[:, :, :orig_h, :orig_w].float()
        probs_f32 = torch.softmax(logits, dim=1)[0].cpu().numpy().astype(np.float32)
        pred_mask_u8 = np.argmax(probs_f32, axis=0).astype(np.uint8)
        return pred_mask_u8, probs_f32
