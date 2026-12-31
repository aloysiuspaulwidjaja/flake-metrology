"""Layer 2A: Unified 2D-material flake detectors and BaseDetector contract."""

from src.detectors.base import (
    BaseDetector,
    DetectionResult,
    FlakeInstance,
    semantic_mask_to_instances,
)
from src.detectors.gmm_detector import GMMFlakeDetector
from src.detectors.maskterial_detector import MaskTerialDetector
from src.detectors.unet_detector import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    OnnxUnetFlakeDetector,
    UnetFlakeDetector,
    build_unet_model,
    preprocess_rgb_to_tensor,
)

__all__ = [
    "BaseDetector",
    "DetectionResult",
    "FlakeInstance",
    "GMMFlakeDetector",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "MaskTerialDetector",
    "OnnxUnetFlakeDetector",
    "UnetFlakeDetector",
    "build_unet_model",
    "preprocess_rgb_to_tensor",
    "semantic_mask_to_instances",
]
