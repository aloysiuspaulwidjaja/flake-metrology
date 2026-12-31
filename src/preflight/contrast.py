"""Layer 1 optical background modeling, de-vignetting, and signed RGB contrast."""

from __future__ import annotations

import cv2
import numpy as np


def _build_quadratic_design(height: int, width: int) -> np.ndarray:
    """Build normalized [-1, 1] 2D quadratic Vandermonde matrix [1, x, y, x^2, xy, y^2]."""
    ys = np.linspace(-1.0, 1.0, height, dtype=np.float64)
    xs = np.linspace(-1.0, 1.0, width, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)
    x = gx.ravel()
    y = gy.ravel()
    return np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])


def fit_background_plane(
    rgb_u8: np.ndarray,
    downsample: int = 8,
    n_iters: int = 3,
    clip_sigma: float = 2.0,
) -> np.ndarray:
    """Fit a smooth 2D quadratic bare-substrate illumination plane per RGB channel.

    Uses robust MAD initialization and iterative residual sigma-clipping so flakes
    and bulk graphite do not bias the estimated illumination surface.
    Returns float32 array of shape (H, W, 3) clamped to [1.0, 255.0].
    """
    if rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
        raise ValueError(f"Expected RGB image (H, W, 3), got shape {rgb_u8.shape}")

    h, w, _ = rgb_u8.shape
    ds_h = max(16, h // max(1, int(downsample)))
    ds_w = max(16, w // max(1, int(downsample)))

    small_f32 = cv2.resize(
        rgb_u8.astype(np.float32), (ds_w, ds_h), interpolation=cv2.INTER_AREA
    )
    design = _build_quadratic_design(ds_h, ds_w)
    plane_small = np.empty((ds_h, ds_w, 3), dtype=np.float32)

    for ch in range(3):
        vals = small_f32[:, :, ch].astype(np.float64).ravel()
        unclipped = (vals > 2.0) & (vals < 253.0)

        if int(np.sum(unclipped)) < 100:
            fallback = float(np.median(vals)) if vals.size else 128.0
            plane_small[:, :, ch] = float(np.clip(fallback, 1.0, 255.0))
            continue

        med = float(np.median(vals[unclipped]))
        mad = float(np.median(np.abs(vals[unclipped] - med)))
        # Keep ±2.5 * MAD band around median to reject large bulk graphite / bright dust
        valid = unclipped & (np.abs(vals - med) <= 2.5 * max(mad, 1.0))

        if int(np.sum(valid)) < 100:
            plane_small[:, :, ch] = float(np.clip(med, 1.0, 255.0))
            continue

        fitted = np.full(vals.shape, med, dtype=np.float64)
        fallback_used = False
        for _ in range(max(1, int(n_iters))):
            if int(np.sum(valid)) < 100:
                fallback_used = True
                break
            coeffs, _, _, _ = np.linalg.lstsq(design[valid], vals[valid], rcond=None)
            fitted = design @ coeffs
            residuals = vals - fitted
            res_std = float(np.std(residuals[valid]))
            new_valid = unclipped & (np.abs(residuals) <= clip_sigma * max(res_std, 1e-6))
            if int(np.sum(new_valid)) < 100:
                valid = new_valid
                fallback_used = True
                break
            valid = new_valid

        if fallback_used:
            const_val = float(np.median(vals[unclipped]))
            plane_small[:, :, ch] = float(np.clip(const_val, 1.0, 255.0))
        else:
            plane_small[:, :, ch] = np.clip(
                fitted.reshape(ds_h, ds_w), 1.0, 255.0
            ).astype(np.float32)

    plane_full = cv2.resize(plane_small, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(plane_full.astype(np.float32), 1.0, 255.0)


def devignette_image(rgb_u8: np.ndarray, bg_plane: np.ndarray) -> np.ndarray:
    """Flatten uneven illumination to the per-channel median of bg_plane."""
    rgb_f32 = rgb_u8.astype(np.float32)
    bg_f32 = bg_plane.astype(np.float32, copy=False)
    median_bg = np.median(bg_f32.reshape(-1, 3), axis=0).astype(np.float32)
    flat = rgb_f32 * (median_bg / np.maximum(bg_f32, 1.0))
    return np.clip(flat, 0.0, 255.0).astype(np.uint8)


def compute_optical_contrast(rgb_u8: np.ndarray, bg_plane: np.ndarray) -> np.ndarray:
    """Compute signed float32 RGB optical contrast C = (I_bg - I_rgb) / max(I_bg, 1.0).

    Signed float32 preserves negative contrast channels (e.g., hBN Blue channel).
    """
    rgb_f32 = rgb_u8.astype(np.float32)
    bg_safe = np.maximum(bg_plane.astype(np.float32, copy=False), 1.0)
    return ((bg_safe - rgb_f32) / bg_safe).astype(np.float32)
