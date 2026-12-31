"""Layer 1 optical pre-flight QC gate: focus, vignetting, saturation, and contrast."""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from src.preflight.contrast import (
    compute_optical_contrast,
    devignette_image,
    fit_background_plane,
)


def compute_vignetting_drop_pct(
    rgb_u8: np.ndarray, mask_bg: np.ndarray | None = None
) -> float:
    """Compute radial brightness drop % from central 20%x20% ROI to four 10%x10% corners."""
    rgb_f32 = rgb_u8.astype(np.float32)
    gray = cv2.cvtColor(rgb_f32, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape

    cy0, cy1 = int(round(0.4 * h)), int(round(0.6 * h))
    cx0, cx1 = int(round(0.4 * w)), int(round(0.6 * w))
    ch = max(1, int(round(0.1 * h)))
    cw = max(1, int(round(0.1 * w)))

    corner_slices = [
        (slice(0, ch), slice(0, cw)),
        (slice(0, ch), slice(w - cw, w)),
        (slice(h - ch, h), slice(0, cw)),
        (slice(h - ch, h), slice(w - cw, w)),
    ]

    if mask_bg is not None:
        bg_bool = mask_bg.astype(bool)
        center_vals = gray[cy0:cy1, cx0:cx1][bg_bool[cy0:cy1, cx0:cx1]]
        corner_means = []
        for ys, xs in corner_slices:
            vals = gray[ys, xs][bg_bool[ys, xs]]
            if vals.size > 0:
                corner_means.append(float(np.mean(vals)))
    else:
        center_vals = gray[cy0:cy1, cx0:cx1].ravel()
        corner_means = [float(np.mean(gray[ys, xs])) for ys, xs in corner_slices]

    if center_vals.size == 0 or not corner_means:
        return 0.0

    center_mean = float(np.mean(center_vals))
    corner_mean = float(np.mean(corner_means))
    return float((center_mean - corner_mean) / max(center_mean, 1.0) * 100.0)


@dataclass
class PreflightResult:
    """Outputs and QC metrics from Layer 1 OpticalPreflightGate."""

    devignetted_rgb: np.ndarray
    contrast_map: np.ndarray
    bg_plane: np.ndarray
    focus_score: float
    focus_ok: bool
    vignetting_before_pct: float
    vignetting_after_pct: float
    clipped_fraction: float
    saturation_ok: bool
    passed: bool
    latency_ms: float


class OpticalPreflightGate:
    """Fast physics-grounded optical QC and illumination normalization gate."""

    def __init__(
        self,
        focus_threshold: float = 15.0,
        max_clipped_frac: float = 0.02,
        downsample: int = 8,
        n_iters: int = 3,
        clip_sigma: float = 2.0,
    ) -> None:
        self.focus_threshold = float(focus_threshold)
        self.max_clipped_frac = float(max_clipped_frac)
        self.downsample = int(downsample)
        self.n_iters = int(n_iters)
        self.clip_sigma = float(clip_sigma)

    def run(self, rgb_u8: np.ndarray) -> PreflightResult:
        """Run focus, saturation, background fitting, de-vignetting, and signed contrast."""
        t0 = time.perf_counter()

        rgb_f32 = rgb_u8.astype(np.float32)
        gray_f32 = cv2.cvtColor(rgb_f32, cv2.COLOR_RGB2GRAY)

        # OpenCV 5.1.0 requires CV_64F input when destination depth is CV_64F.
        focus_score = float(cv2.Laplacian(gray_f32.astype(np.float64), cv2.CV_64F).var())
        focus_ok = bool(focus_score >= self.focus_threshold)

        # Fresnel / saturation guardrail
        clipped_mask = np.any((rgb_u8 <= 2) | (rgb_u8 >= 253), axis=-1)
        clipped_fraction = float(np.mean(clipped_mask))
        saturation_ok = bool(clipped_fraction <= self.max_clipped_frac)

        # Illumination normalization and signed optical contrast
        vignetting_before_pct = compute_vignetting_drop_pct(rgb_u8)
        bg_plane = fit_background_plane(
            rgb_u8,
            downsample=self.downsample,
            n_iters=self.n_iters,
            clip_sigma=self.clip_sigma,
        )
        devignetted_rgb = devignette_image(rgb_u8, bg_plane)
        contrast_map = compute_optical_contrast(rgb_u8, bg_plane)
        vignetting_after_pct = compute_vignetting_drop_pct(devignetted_rgb)

        latency_ms = float((time.perf_counter() - t0) * 1000.0)
        return PreflightResult(
            devignetted_rgb=devignetted_rgb,
            contrast_map=contrast_map,
            bg_plane=bg_plane,
            focus_score=focus_score,
            focus_ok=focus_ok,
            vignetting_before_pct=vignetting_before_pct,
            vignetting_after_pct=vignetting_after_pct,
            clipped_fraction=clipped_fraction,
            saturation_ok=saturation_ok,
            passed=bool(focus_ok and saturation_ok),
            latency_ms=latency_ms,
        )
