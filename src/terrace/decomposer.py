"""Layer 2B: Sub-Flake Terrace & Cleanliness Decomposer.

Three transparent, physics-grounded stages operating on predicted 1-Layer components:
    - Stage A: Speck removal (area < min_area_px).
    - Stage C (attempted first on heterogeneous components): Bimodal GMM terrace split
      along the calibrated 1L -> 2L signed optical contrast axis (BIC gain + step check)
      so merged 1L/2L flakes are decomposed cleanly instead of discarded whole.
    - Stage B: Contrast-band & Mahalanobis unimodality gate rejecting non-1L debris,
      bright bulk graphite, dark shadows, and misclassified thicker terraces.
"""

from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sklearn.mixture import GaussianMixture
from tqdm import tqdm

from src.adapters.base import MicroscopeAdapter, ScanTile
from src.preflight import OpticalPreflightGate, PreflightResult, compute_optical_contrast, fit_background_plane

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROFILE_PATH = REPO_ROOT / "weights" / "terrace" / "terrace_profile_graphene_h.json"


@dataclass
class CleanFlakeComponent:
    """Single validated, clean 1-Layer sub-flake component produced by Layer 2B."""

    component_id: int
    class_id: int
    area_px: int
    bbox_xyxy: tuple[int, int, int, int]
    centroid_xy: tuple[float, float]
    was_terrace_split: bool
    split_removed_px: int
    mean_contrast_rgb: tuple[float, float, float]
    contrast_std: float
    cleanliness_score: float
    largest_clean_1L_area_px: int


@dataclass
class TerraceDecompositionResult:
    """Refined semantic mask and decomposition diagnostics from Layer 2B."""

    refined_mask: np.ndarray
    clean_1L_components: list[CleanFlakeComponent]
    n_specks_removed: int
    n_terrace_splits: int
    n_contrast_rejected: int
    latency_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)


def _trim_percentiles(arr: np.ndarray, lo: float = 1.0, hi: float = 99.0) -> np.ndarray:
    if arr.shape[0] < 100:
        return arr
    low_b = np.percentile(arr, lo, axis=0)
    high_b = np.percentile(arr, hi, axis=0)
    keep = np.all((arr >= low_b) & (arr <= high_b), axis=1)
    return arr[keep] if int(np.sum(keep)) >= 50 else arr


def compute_component_cleanliness(
    pts_rgb: np.ndarray,
    comp_mask_bool: np.ndarray,
    sigma_ref: float,
) -> tuple[float, float]:
    """Compute (contrast_std, cleanliness_score in [0, 1]) from optical homogeneity & solidity."""
    if pts_rgb.shape[0] == 0:
        return 0.0, 0.0
    contrast_std = float(np.linalg.norm(np.std(pts_rgb.astype(np.float64), axis=0)))
    homogeneity = math.exp(-contrast_std / max(float(sigma_ref), 0.01))

    comp_u8 = comp_mask_bool.astype(np.uint8)
    contours, _ = cv2.findContours(comp_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(largest))
        hull_area = float(cv2.contourArea(cv2.convexHull(largest)))
        solidity = (area / hull_area) if hull_area > 1e-6 else 0.0
    else:
        solidity = 0.0
    solidity = float(np.clip(solidity, 0.0, 1.0))

    cleanliness = float(np.clip(0.6 * homogeneity + 0.4 * solidity, 0.0, 1.0))
    return contrast_std, cleanliness


def fit_1L_contrast_profile(
    adapter: MicroscopeAdapter,
    train_tiles: list[ScanTile],
    reg_covar: float = 1e-6,
    max_samples_per_class: int = 100000,
    seed: int = 42,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Fit leakage-free 1L signed-RGB optical contrast profile strictly on training tiles."""
    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    def _extract_one(tile: ScanTile) -> tuple[list[np.ndarray], list[np.ndarray], list[float]]:
        rgb = adapter.load_tile_image(tile)
        mask = adapter.load_tile_mask(tile)
        if mask is None or not np.any((mask == 1) | (mask == 2)):
            return [], [], []
        bg = fit_background_plane(rgb)
        cmap = compute_optical_contrast(rgb, bg)
        c1_out: list[np.ndarray] = []
        c2_out: list[np.ndarray] = []
        std_out: list[float] = []

        for cid, bucket in ((1, c1_out), (2, c2_out)):
            bmask = (mask == cid).astype(np.uint8)
            if not np.any(bmask):
                continue
            eroded = cv2.erode(bmask, erode_k, iterations=1)
            use_m = eroded if int(np.count_nonzero(eroded)) >= 10 else bmask
            pts = cmap[use_m > 0].astype(np.float64)
            if pts.shape[0] > 0:
                bucket.append(pts)
            if cid == 1:
                n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(use_m, connectivity=8)
                for lbl in range(1, n_lbl):
                    if int(stats[lbl, cv2.CC_STAT_AREA]) >= 50:
                        comp_pts = cmap[lbls == lbl].astype(np.float64)
                        std_out.append(float(np.linalg.norm(np.std(comp_pts, axis=0))))
        return c1_out, c2_out, std_out

    c1_chunks: list[np.ndarray] = []
    c2_chunks: list[np.ndarray] = []
    comp_stds: list[float] = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for c1_p, c2_p, s_p in tqdm(
            ex.map(_extract_one, train_tiles),
            total=len(train_tiles),
            desc="Calibrating 1L contrast profile",
        ):
            c1_chunks.extend(c1_p)
            c2_chunks.extend(c2_p)
            comp_stds.extend(s_p)

    if not c1_chunks or not c2_chunks:
        raise RuntimeError("Failed to collect sufficient 1L/2L contrast samples from train tiles.")

    rng = np.random.default_rng(seed)
    c1 = np.vstack(c1_chunks)
    c2 = np.vstack(c2_chunks)
    if c1.shape[0] > max_samples_per_class:
        c1 = c1[rng.choice(c1.shape[0], size=max_samples_per_class, replace=False)]
    if c2.shape[0] > max_samples_per_class:
        c2 = c2[rng.choice(c2.shape[0], size=max_samples_per_class, replace=False)]

    c1 = _trim_percentiles(c1, 1.0, 99.0)
    c2 = _trim_percentiles(c2, 1.0, 99.0)

    mean_1l = np.mean(c1, axis=0)
    std_1l = np.std(c1, axis=0)
    cov_1l = np.cov(c1, rowvar=False) + reg_covar * np.eye(3, dtype=np.float64)
    _ = np.linalg.cholesky(cov_1l)  # validate PD

    mean_2l = np.mean(c2, axis=0)
    step_vec = mean_2l - mean_1l
    step_l2 = float(np.linalg.norm(step_vec))
    step_unit = (step_vec / step_l2) if step_l2 > 1e-6 else np.array([0.57735, 0.57735, 0.57735])
    step_rg = float(0.5 * (step_vec[0] + step_vec[1]))

    sigma_ref = float(np.median(comp_stds)) if comp_stds else float(np.linalg.norm(std_1l))
    return {
        "n_train_tiles": len(train_tiles),
        "n_1L_pixels_used": int(c1.shape[0]),
        "n_2L_pixels_used": int(c2.shape[0]),
        "n_1L_components_used": len(comp_stds),
        "mean_rgb": [float(x) for x in mean_1l],
        "std_rgb": [float(x) for x in std_1l],
        "cov_rgb": [[float(v) for v in row] for row in cov_1l.tolist()],
        "mean_2L_rgb": [float(x) for x in mean_2l],
        "terrace_step_vec_rgb": [float(x) for x in step_vec],
        "step_unit_vec_rgb": [float(x) for x in step_unit],
        "expected_terrace_step_l2": step_l2,
        "expected_terrace_step_rg": step_rg,
        "sigma_ref": sigma_ref,
        "mahalanobis_threshold": 2.8,
        "split_std_thresh": 0.045,
        "min_terrace_step": 0.055,
        "min_rg_contrast": 0.02,
    }


class TerraceCalibrator:
    """Wrapper to fit, save, and load calibrated 1L signed-RGB optical contrast profiles."""

    def __init__(self, profile: dict[str, Any]) -> None:
        self.profile = profile

    @classmethod
    def fit(
        cls,
        adapter: MicroscopeAdapter,
        train_tiles: list[ScanTile],
        **kwargs: Any,
    ) -> "TerraceCalibrator":
        return cls(fit_1L_contrast_profile(adapter, train_tiles, **kwargs))

    def save(self, path: Path | str = DEFAULT_PROFILE_PATH) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.profile, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: Path | str = DEFAULT_PROFILE_PATH) -> dict[str, Any]:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Terrace calibration profile not found: {p}")
        return json.loads(p.read_text(encoding="utf-8"))


class SubFlakeTerraceDecomposer:
    """Physics-grounded Layer 2B post-processor for 1-Layer flake cleanliness & terrace splitting."""

    def __init__(
        self,
        profile: dict[str, Any],
        min_area_px: int = 50,
        min_split_area_px: int = 120,
        mahalanobis_max: float | None = None,
        min_rg_contrast: float | None = None,
        split_std_thresh: float | None = None,
        min_terrace_step: float | None = None,
        min_bic_gain: float = 10.0,
        preflight_gate: OpticalPreflightGate | None = None,
    ) -> None:
        self.profile = profile
        self.min_area_px = int(min_area_px)
        self.min_split_area_px = int(min_split_area_px)
        self.mahalanobis_max = float(
            mahalanobis_max if mahalanobis_max is not None else profile.get("mahalanobis_threshold", 2.8)
        )
        self.min_rg_contrast = float(
            min_rg_contrast if min_rg_contrast is not None else profile.get("min_rg_contrast", 0.02)
        )
        self.split_std_thresh = float(
            split_std_thresh if split_std_thresh is not None else profile.get("split_std_thresh", 0.045)
        )
        self.min_terrace_step = float(
            min_terrace_step if min_terrace_step is not None else profile.get("min_terrace_step", 0.055)
        )
        self.min_bic_gain = float(min_bic_gain)
        self.preflight_gate = preflight_gate if preflight_gate is not None else OpticalPreflightGate()

        self.mean_1l = np.asarray(profile["mean_rgb"], dtype=np.float64)
        self.cov_1l = np.asarray(profile["cov_rgb"], dtype=np.float64)
        self.inv_cov_1l = np.linalg.inv(self.cov_1l)
        self.step_unit = np.asarray(profile["step_unit_vec_rgb"], dtype=np.float64)
        self.step_unit = self.step_unit / max(float(np.linalg.norm(self.step_unit)), 1e-8)
        self.expected_step_l2 = float(profile.get("expected_terrace_step_l2", 0.15))
        self.sigma_ref = float(profile.get("sigma_ref", 0.035))
        self._open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    @classmethod
    def from_profile_path(
        cls,
        path: Path | str = DEFAULT_PROFILE_PATH,
        **kwargs: Any,
    ) -> "SubFlakeTerraceDecomposer":
        return cls(TerraceCalibrator.load(path), **kwargs)

    def _mahalanobis(self, vec_rgb: np.ndarray) -> float:
        d = vec_rgb.astype(np.float64) - self.mean_1l
        val = float(d @ self.inv_cov_1l @ d)
        return math.sqrt(max(val, 0.0))

    def _passes_stage_b(self, pts_rgb: np.ndarray) -> tuple[bool, float, float]:
        """Return (passes, mahalanobis_dist, proj_delta_along_step)."""
        med = np.median(pts_rgb.astype(np.float64), axis=0)
        mh = self._mahalanobis(med)
        proj_delta = float((med - self.mean_1l) @ self.step_unit)
        pos_ok = (med[0] > self.min_rg_contrast) and (med[1] > self.min_rg_contrast)
        passes = bool(pos_ok and mh <= self.mahalanobis_max)
        return passes, mh, proj_delta

    def _try_bimodal_split(
        self,
        pts_rgb: np.ndarray,
        ys: np.ndarray,
        xs: np.ndarray,
    ) -> tuple[bool, np.ndarray, np.ndarray]:
        """Attempt 1D GMM bimodal split along the calibrated 1L->2L optical step axis.

        Returns (did_split, is_low_cluster_bool, is_high_cluster_bool).
        """
        n_pts = pts_rgb.shape[0]
        proj = ((pts_rgb.astype(np.float64) - self.mean_1l) @ self.step_unit).reshape(-1, 1)

        if n_pts > 4000:
            rng = np.random.default_rng(42)
            idx = rng.choice(n_pts, size=4000, replace=False)
            fit_proj = proj[idx]
        else:
            fit_proj = proj

        try:
            gmm1 = GaussianMixture(
                n_components=1, covariance_type="full", random_state=42, max_iter=60
            ).fit(fit_proj)
            gmm2 = GaussianMixture(
                n_components=2, covariance_type="full", random_state=42, n_init=2, max_iter=60
            ).fit(fit_proj)
        except ValueError:
            return False, np.ones(n_pts, dtype=bool), np.zeros(n_pts, dtype=bool)

        bic1 = float(gmm1.bic(fit_proj))
        bic2 = float(gmm2.bic(fit_proj))
        if not (bic2 < bic1 - self.min_bic_gain):
            return False, np.ones(n_pts, dtype=bool), np.zeros(n_pts, dtype=bool)

        means = gmm2.means_.ravel()
        sep = float(abs(means[1] - means[0]))
        if sep < self.min_terrace_step:
            return False, np.ones(n_pts, dtype=bool), np.zeros(n_pts, dtype=bool)

        high_cluster = int(np.argmax(means))
        labels = gmm2.predict(proj)
        high_mask = labels == high_cluster
        low_mask = ~high_mask

        min_cluster_px = max(25, int(0.05 * n_pts))
        if int(np.sum(high_mask)) < min_cluster_px or int(np.sum(low_mask)) < min_cluster_px:
            return False, np.ones(n_pts, dtype=bool), np.zeros(n_pts, dtype=bool)

        # Check mean optical contrast separation on the actual full-component clusters
        mu_lo = float(np.mean(proj[low_mask]))
        mu_hi = float(np.mean(proj[high_mask]))
        if (mu_hi - mu_lo) < self.min_terrace_step:
            return False, np.ones(n_pts, dtype=bool), np.zeros(n_pts, dtype=bool)

        return True, low_mask, high_mask

    def _make_clean_component(
        self,
        comp_id: int,
        comp_mask_bool: np.ndarray,
        cmap: np.ndarray,
        was_split: bool,
        removed_px: int,
        largest_clean_1l_area: int,
    ) -> CleanFlakeComponent:
        ys, xs = np.nonzero(comp_mask_bool)
        area = int(ys.size)
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        cx, cy = float(xs.mean()), float(ys.mean())
        pts = cmap[ys, xs]
        mean_rgb = tuple(float(v) for v in np.mean(pts.astype(np.float64), axis=0).tolist())
        c_std, clean_score = compute_component_cleanliness(pts, comp_mask_bool, self.sigma_ref)
        return CleanFlakeComponent(
            component_id=comp_id,
            class_id=1,
            area_px=area,
            bbox_xyxy=(x0, y0, x1, y1),
            centroid_xy=(cx, cy),
            was_terrace_split=bool(was_split),
            split_removed_px=int(removed_px),
            mean_contrast_rgb=mean_rgb,  # type: ignore[arg-type]
            contrast_std=float(c_std),
            cleanliness_score=float(clean_score),
            largest_clean_1L_area_px=int(largest_clean_1l_area),
        )

    def decompose(
        self,
        rgb_u8: np.ndarray,
        semantic_mask_u8: np.ndarray,
        preflight_result: PreflightResult | None = None,
    ) -> TerraceDecompositionResult:
        """Refine predicted 1L components using Stage A (speck), Stage C (split), Stage B (contrast)."""
        if preflight_result is not None:
            cmap = preflight_result.contrast_map
        else:
            pf = self.preflight_gate.run(rgb_u8)
            cmap = pf.contrast_map

        t0 = time.perf_counter()
        refined = semantic_mask_u8.astype(np.uint8, copy=True)
        mono_bin = (semantic_mask_u8 == 1).astype(np.uint8)

        n_specks = 0
        n_splits = 0
        n_rejected = 0
        clean_comps_raw: list[tuple[np.ndarray, bool, int]] = []

        if np.any(mono_bin):
            n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mono_bin, connectivity=8)
            for lbl in range(1, n_lbl):
                area = int(stats[lbl, cv2.CC_STAT_AREA])
                comp_bool = labels == lbl

                # Stage A: Speck removal
                if area < self.min_area_px:
                    refined[comp_bool] = 0
                    n_specks += 1
                    continue

                ys, xs = np.nonzero(comp_bool)
                pts = cmap[ys, xs]
                std_norm = float(np.linalg.norm(np.std(pts.astype(np.float64), axis=0)))

                # Stage C: Attempt bimodal split FIRST on heterogeneous components
                did_split = False
                if area >= self.min_split_area_px and std_norm > self.split_std_thresh:
                    did_split, low_mask, high_mask = self._try_bimodal_split(pts, ys, xs)
                    if did_split:
                        n_splits += 1
                        # Re-label higher-contrast terrace pixels as class 2
                        refined[ys[high_mask], xs[high_mask]] = 2

                        # Light morphological opening on candidate 1L pixels to drop 1-px fringe
                        cand_1l = np.zeros_like(mono_bin)
                        cand_1l[ys[low_mask], xs[low_mask]] = 1
                        opened_1l = cv2.morphologyEx(cand_1l, cv2.MORPH_OPEN, self._open_kernel)
                        # Fringe pixels trimmed by opening revert to background (0)
                        fringe = (cand_1l == 1) & (opened_1l == 0)
                        refined[fringe] = 0

                        sub_n, sub_lbls, sub_stats, _ = cv2.connectedComponentsWithStats(
                            opened_1l, connectivity=8
                        )
                        removed_total = int(np.sum(high_mask)) + int(np.sum(fringe))
                        for sl in range(1, sub_n):
                            sub_area = int(sub_stats[sl, cv2.CC_STAT_AREA])
                            sub_bool = sub_lbls == sl
                            if sub_area < self.min_area_px:
                                refined[sub_bool] = 0
                                n_specks += 1
                                removed_total += sub_area
                                continue
                            s_ys, s_xs = np.nonzero(sub_bool)
                            s_pts = cmap[s_ys, s_xs]
                            ok, _mh, p_delta = self._passes_stage_b(s_pts)
                            if ok:
                                clean_comps_raw.append((sub_bool, True, removed_total))
                            else:
                                # Re-label thicker rejected sub-component to 2, else background 0
                                refined[sub_bool] = 2 if p_delta > 0.7 * self.expected_step_l2 else 0
                                n_rejected += 1
                                removed_total += sub_area
                        continue

                # Stage B: Contrast-band & unimodality gate for unsplit components
                ok, _mh, p_delta = self._passes_stage_b(pts)
                if ok:
                    clean_comps_raw.append((comp_bool, False, 0))
                else:
                    refined[comp_bool] = 2 if p_delta > 0.7 * self.expected_step_l2 else 0
                    n_rejected += 1

        largest_clean = max((int(np.sum(m)) for m, _, _ in clean_comps_raw), default=0)
        clean_components: list[CleanFlakeComponent] = []
        for idx, (comp_bool, was_split, rem_px) in enumerate(
            sorted(clean_comps_raw, key=lambda x: -int(np.sum(x[0]))), start=1
        ):
            clean_components.append(
                self._make_clean_component(
                    comp_id=idx,
                    comp_mask_bool=comp_bool,
                    cmap=cmap,
                    was_split=was_split,
                    removed_px=rem_px,
                    largest_clean_1l_area=largest_clean,
                )
            )

        latency_ms = float((time.perf_counter() - t0) * 1000.0)
        return TerraceDecompositionResult(
            refined_mask=refined,
            clean_1L_components=clean_components,
            n_specks_removed=int(n_specks),
            n_terrace_splits=int(n_splits),
            n_contrast_rejected=int(n_rejected),
            latency_ms=latency_ms,
            metadata={
                "mahalanobis_max": self.mahalanobis_max,
                "split_std_thresh": self.split_std_thresh,
                "min_terrace_step": self.min_terrace_step,
            },
        )
