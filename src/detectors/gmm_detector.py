"""Classical 2DMatGMM optical-contrast flake detector wrapped to BaseDetector.

Reused directly from third_party/2DMatGMM:
    - MaterialDetector.get_mean_background_values_numba (histogram-mode BGR background)
    - MaterialDetector.calculate_contrast_image (C_bgr = I_bgr / mean_bg_bgr - 1.0)
    - MaterialDetector._generate_mh_distance_map_from_contrast_image (Numba inverse-Cholesky MD)
    - FalsePositiveDetector/models/classifier_L2_logistic.joblib (shape L2 FP filter)

Adaptations for multi-setup Real_GrapheneH:
    - Supervised 5-class (0=BG, 1=1L, 2=2L, 3=3L, 4=4L) empirical Gaussian fit on training masks
      so Background competes in Mahalanobis space (prevents bare-substrate FP explosion when 1L
      contrast sits only ~2.6 sigma from [0, 0, 0]).
    - Zero-guards on background mean and contour convex hull area.
    - Skips slow per-flake Shannon entropy calculation during benchmark inference.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
from skimage.morphology import disk
from tqdm import tqdm

from src.adapters.base import MicroscopeAdapter, ScanTile
from src.detectors.base import BaseDetector, DetectionResult, semantic_mask_to_instances

REPO_ROOT = Path(__file__).resolve().parents[2]
MATGMM_ROOT = REPO_ROOT / "third_party" / "2DMatGMM"
DEFAULT_FP_MODEL_PATH = (
    MATGMM_ROOT / "FalsePositiveDetector" / "models" / "classifier_L2_logistic.joblib"
)
DEFAULT_GMM_PARAMS_PATH = REPO_ROOT / "weights" / "gmm" / "gmm_graphene_h.json"

if str(MATGMM_ROOT) not in sys.path:
    sys.path.insert(0, str(MATGMM_ROOT))
from GMMDetector.Detector import MaterialDetector


def _compute_safe_bg_bgr(bgr_u8: np.ndarray) -> np.ndarray:
    """Compute BGR mode background via 2DMatGMM Numba kernel with safe channel median fallback."""
    mean_bg = MaterialDetector.get_mean_background_values_numba(bgr_u8).astype(np.float32)
    if np.any(mean_bg <= 1.0) or not np.all(np.isfinite(mean_bg)):
        fallback = np.median(bgr_u8.reshape(-1, 3), axis=0).astype(np.float32)
        mean_bg = np.where((mean_bg <= 1.0) | ~np.isfinite(mean_bg), np.maximum(fallback, 1.0), mean_bg)
    return mean_bg.astype(np.float32)


def _trim_percentiles(arr: np.ndarray, lo: float = 1.0, hi: float = 99.0) -> np.ndarray:
    """Trim extreme per-channel outliers before empirical mean/covariance estimation."""
    if arr.shape[0] < 100:
        return arr
    low_b = np.percentile(arr, lo, axis=0)
    high_b = np.percentile(arr, hi, axis=0)
    keep = np.all((arr >= low_b) & (arr <= high_b), axis=1)
    return arr[keep] if int(np.sum(keep)) >= 50 else arr


class GMMFlakeDetector(BaseDetector):
    """5-class (0=BG, 1..4=layers) Mahalanobis GMM detector reusing 2DMatGMM Numba kernels."""

    def __init__(
        self,
        contrast_dict: dict[str, Any],
        std_threshold: float = 5.0,
        size_threshold: int = 200,
        score_threshold: float = 0.3,
        min_area_px: int = 50,
        fp_model_path: Path | str | None = DEFAULT_FP_MODEL_PATH,
    ) -> None:
        self.name = "2DMatGMM"
        self.device = "cpu"
        self.contrast_dict = contrast_dict
        self.std_threshold = float(std_threshold)
        self.size_threshold = int(size_threshold)
        self.score_threshold = float(score_threshold)
        self.min_area_px = int(min_area_px)

        self.class_ids: list[int] = sorted(int(k) for k in contrast_dict.keys())
        means = []
        inv_chols = []
        for cid in self.class_ids:
            entry = contrast_dict[str(cid)]
            c = entry["contrast"]
            means.append([float(c["b"]), float(c["g"]), float(c["r"])])
            cov = np.asarray(entry["covariance_matrix"], dtype=np.float64)
            inv_chols.append(np.linalg.inv(np.linalg.cholesky(cov)))
        self.contrast_means = np.asarray(means, dtype=np.float32)
        self.inv_cholesky_matrices = np.asarray(inv_chols, dtype=np.float32)

        self.fp_detector: Any = None
        if fp_model_path is not None:
            fp_path = Path(fp_model_path)
            if fp_path.is_file():
                self.fp_detector = joblib.load(str(fp_path))

    @classmethod
    def fit_from_tiles(
        cls,
        adapter: MicroscopeAdapter,
        tiles: list[ScanTile],
        reg_covar: float = 1e-6,
        max_samples_per_class: int = 50000,
        bg_clip_abs: float = 0.08,
        seed: int = 42,
        **init_kwargs: Any,
    ) -> "GMMFlakeDetector":
        """Fit supervised 5-class (0=BG, 1..4=layers) BGR contrast Gaussians on training tiles."""
        rng = np.random.default_rng(seed)
        samples: dict[int, list[np.ndarray]] = {cid: [] for cid in (0, 1, 2, 3, 4)}
        erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        per_tile_bg_cap = max(200, int(np.ceil(max_samples_per_class / max(1, len(tiles)))) * 2)

        for tile in tqdm(tiles, desc="Fitting 2DMatGMM (BGR contrasts)", leave=False):
            rgb_u8 = adapter.load_tile_image(tile)
            mask = adapter.load_tile_mask(tile)
            if mask is None:
                continue

            bgr_u8 = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
            bgr_blur = cv2.medianBlur(bgr_u8, 5)
            mean_bg = _compute_safe_bg_bgr(bgr_blur)
            contrast_bgr = MaterialDetector.calculate_contrast_image(bgr_blur, mean_bg)

            # Background class (0): bare substrate within [-bg_clip_abs, +bg_clip_abs]
            bg_coords = np.argwhere(mask == 0)
            if bg_coords.shape[0] > 0:
                if bg_coords.shape[0] > per_tile_bg_cap:
                    pick = rng.choice(bg_coords.shape[0], size=per_tile_bg_cap, replace=False)
                    bg_coords = bg_coords[pick]
                bg_c = contrast_bgr[bg_coords[:, 0], bg_coords[:, 1]]
                bare = np.all(np.abs(bg_c) <= bg_clip_abs, axis=1)
                if np.any(bare):
                    samples[0].append(bg_c[bare].astype(np.float64))

            # Flake classes (1..4): erode 3x3 ellipse per 2DMatGMM preprocessor_functions.py
            for cid in (1, 2, 3, 4):
                bin_m = (mask == cid).astype(np.uint8)
                if not np.any(bin_m):
                    continue
                eroded = cv2.erode(bin_m, erode_k, iterations=1)
                use_m = eroded if int(np.count_nonzero(eroded)) >= 10 else bin_m
                pts = contrast_bgr[use_m > 0].astype(np.float64)
                if pts.shape[0] > 0:
                    samples[cid].append(pts)

        contrast_dict: dict[str, Any] = {}
        for cid in (0, 1, 2, 3, 4):
            if not samples[cid]:
                raise ValueError(f"No training contrast samples collected for class {cid}.")
            arr = np.vstack(samples[cid])
            if arr.shape[0] > max_samples_per_class:
                pick = rng.choice(arr.shape[0], size=max_samples_per_class, replace=False)
                arr = arr[pick]
            arr = _trim_percentiles(arr, lo=1.0, hi=99.0)
            mean = np.mean(arr, axis=0)
            cov = np.cov(arr, rowvar=False) + reg_covar * np.eye(3, dtype=np.float64)
            # Validate positive definite Cholesky
            _ = np.linalg.cholesky(cov)
            contrast_dict[str(cid)] = {
                "contrast": {
                    "b": float(mean[0]),
                    "g": float(mean[1]),
                    "r": float(mean[2]),
                },
                "covariance_matrix": [[float(v) for v in row] for row in cov.tolist()],
                "n_samples_used": int(arr.shape[0]),
            }

        return cls(contrast_dict=contrast_dict, **init_kwargs)

    def save(self, path: Path | str = DEFAULT_GMM_PARAMS_PATH) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.contrast_dict, indent=2, sort_keys=True), encoding="utf-8")
        return out

    @classmethod
    def load(
        cls,
        path: Path | str = DEFAULT_GMM_PARAMS_PATH,
        **init_kwargs: Any,
    ) -> "GMMFlakeDetector":
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"GMM parameters file not found: {p}")
        contrast_dict = json.loads(p.read_text(encoding="utf-8"))
        return cls(contrast_dict=contrast_dict, **init_kwargs)

    def _score_contour_confidence(self, contour: np.ndarray) -> float:
        if self.fp_detector is None:
            return 1.0
        hull = cv2.convexHull(contour)
        hull_area = float(cv2.contourArea(hull))
        area = float(cv2.contourArea(contour))
        if hull_area <= 1e-6 or area <= 1e-6:
            return 0.0
        arc = float(cv2.arcLength(contour, True))
        solidity = area / hull_area
        arcarea = arc / (area ** 0.5)
        fp_prob = float(self.fp_detector.predict_proba([[arcarea, solidity]])[0][0])
        return float(np.clip(1.0 - fp_prob, 0.0, 1.0))

    def predict(self, rgb_u8: np.ndarray) -> DetectionResult:
        if rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
            raise ValueError(f"Expected RGB image (H, W, 3), got shape {rgb_u8.shape}")

        t0 = time.perf_counter()
        h, w, _ = rgb_u8.shape
        bgr_u8 = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
        bgr_blur = cv2.medianBlur(bgr_u8, 5)
        mean_bg = _compute_safe_bg_bgr(bgr_blur)
        contrast_bgr = MaterialDetector.calculate_contrast_image(bgr_blur, mean_bg)

        # (K, H, W) Mahalanobis distance map via 2DMatGMM Numba kernel
        mh_map = MaterialDetector._generate_mh_distance_map_from_contrast_image(
            contrast_bgr, self.contrast_means, self.inv_cholesky_matrices
        )
        min_idx = np.argmin(mh_map, axis=0)
        min_dist = np.take_along_axis(mh_map, min_idx[None, ...], axis=0)[0]

        cls_lookup = np.asarray(self.class_ids, dtype=np.uint8)
        raw_mask = cls_lookup[min_idx]
        raw_mask[min_dist > self.std_threshold] = 0

        semantic_mask = np.zeros((h, w), dtype=np.uint8)
        conf_map = np.zeros((h, w), dtype=np.float32)
        open_fp = disk(2)

        for cid in (1, 2, 3, 4):
            if cid not in self.class_ids:
                continue
            layer_mask = (raw_mask == cid).astype(np.uint8)
            layer_mask = cv2.morphologyEx(layer_mask, cv2.MORPH_OPEN, open_fp)
            if int(cv2.countNonZero(layer_mask)) < self.size_threshold:
                continue

            num_labels, labeled = cv2.connectedComponents(layer_mask, connectivity=4)
            for lbl in range(1, num_labels):
                comp = (labeled == lbl).astype(np.uint8)
                area = int(cv2.countNonZero(comp))
                if area < self.size_threshold:
                    continue
                contours, _ = cv2.findContours(
                    comp, mode=cv2.RETR_EXTERNAL, method=cv2.CHAIN_APPROX_NONE
                )
                if not contours:
                    continue
                largest = max(contours, key=cv2.contourArea)
                conf = self._score_contour_confidence(largest)
                if conf < self.score_threshold:
                    continue

                filled = np.zeros((h, w), dtype=np.uint8)
                cv2.drawContours(filled, [largest], -1, 1, -1)
                region = filled > 0
                semantic_mask[region] = np.uint8(cid)
                conf_map[region] = conf

        latency_ms = float((time.perf_counter() - t0) * 1000.0)
        instances = semantic_mask_to_instances(
            semantic_mask, conf_map=conf_map, min_area_px=self.min_area_px
        )
        return DetectionResult(
            detector_name=self.name,
            semantic_mask=semantic_mask,
            instances=instances,
            latency_ms=latency_ms,
            probs=None,
            metadata={"mean_bg_bgr": [float(v) for v in mean_bg.tolist()]},
        )

    def close(self) -> None:
        self.fp_detector = None
        super().close()
