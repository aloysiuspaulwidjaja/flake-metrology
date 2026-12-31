"""Layer 4A: Statistical yield analytics, bootstrap 95% CIs, and non-parametric recipe comparisons."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy import stats


@dataclass
class BatchYieldSummary:
    """Tile-normalized monolayer yield and device-usability summary for one scan batch."""

    batch_name: str
    n_tiles: int
    total_1L_flakes: int
    usable_1L_flakes: int
    yield_1L_per_100_tiles: float
    usable_1L_per_100_tiles: float
    usable_ci95_low: float
    usable_ci95_high: float
    median_area_um2: float
    mean_beam_area_um2: float
    touching_terrace_rate: float
    k3_reloc_ready_rate: float


@dataclass
class RecipeComparisonResult:
    """Non-parametric hypothesis test comparing batch/recipe usable 1L yields."""

    test_name: str
    statistic: float
    p_value: float
    effect_size_cliffs_delta: float | None
    best_batch: str
    uplift_pct: float


def cliffs_delta(x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray) -> float:
    """Compute exact vectorized Cliff's delta effect size in [-1, 1] for x vs. y."""
    a = np.asarray(x, dtype=np.float64).ravel()
    b = np.asarray(y, dtype=np.float64).ravel()
    if a.size == 0 or b.size == 0:
        return 0.0
    # Chunk rows if product is very large to keep memory tiny
    n_a, n_b = a.size, b.size
    if n_a * n_b <= 4_000_000:
        diff = a[:, None] - b[None, :]
        return float((np.sum(diff > 0) - np.sum(diff < 0)) / (n_a * n_b))
    chunk = max(1, 2_000_000 // max(n_b, 1))
    wins = 0
    losses = 0
    for start in range(0, n_a, chunk):
        diff = a[start : start + chunk, None] - b[None, :]
        wins += int(np.sum(diff > 0))
        losses += int(np.sum(diff < 0))
    return float((wins - losses) / (n_a * n_b))


def _bootstrap_yield_ci95(
    tile_usable_counts: np.ndarray,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute 95% percentile bootstrap CI for usable_1L_per_100_tiles."""
    n = int(tile_usable_counts.size)
    if n == 0:
        return 0.0, 0.0
    if float(np.std(tile_usable_counts)) == 0.0:
        val = float(np.mean(tile_usable_counts) * 100.0)
        return val, val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_bootstrap), n))
    boot_means = tile_usable_counts[idx].mean(axis=1) * 100.0
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return float(lo), float(hi)


class YieldAnalyzer:
    """Statistical yield analyzer for real microscope batches and exfoliation recipe sweeps."""

    def __init__(
        self,
        n_bootstrap: int = 1000,
        seed: int = 42,
        touching_dist_um: float = 1.25,
        pixel_size_source: str = "nominal_0.25um_px",
    ) -> None:
        self.n_bootstrap = int(n_bootstrap)
        self.seed = int(seed)
        self.touching_dist_um = float(touching_dist_um)  # 5 px @ 0.25 um/px
        self.pixel_size_source = str(pixel_size_source)

    def summarize_batch(
        self,
        batch_name: str,
        n_tiles: int,
        flake_records: list[dict[str, Any]],
        tile_usable_counts: np.ndarray | None = None,
    ) -> BatchYieldSummary:
        """Compute tile-normalized yield metrics and 1,000-resample bootstrap 95% CIs."""
        n_tiles_i = int(n_tiles)
        total_1l = len(flake_records)
        usable_1l = sum(1 for r in flake_records if bool(r.get("is_device_usable", False)))

        if tile_usable_counts is None:
            per_tile: dict[str, int] = {}
            for r in flake_records:
                if bool(r.get("is_device_usable", False)):
                    tid = str(r["tile_id"])
                    per_tile[tid] = per_tile.get(tid, 0) + 1
            counts_list = list(per_tile.values())
            if len(counts_list) < n_tiles_i:
                counts_list.extend([0] * (n_tiles_i - len(counts_list)))
            tile_counts = np.asarray(counts_list[:n_tiles_i], dtype=np.float64)
        else:
            tile_counts = np.asarray(tile_usable_counts, dtype=np.float64).ravel()

        scale = 100.0 / max(n_tiles_i, 1)
        yield_1l = float(total_1l * scale)
        usable_yield = float(usable_1l * scale)
        ci_lo, ci_hi = _bootstrap_yield_ci95(
            tile_counts, n_bootstrap=self.n_bootstrap, seed=self.seed
        )

        if total_1l > 0:
            areas = np.asarray([float(r["area_um2"]) for r in flake_records], dtype=np.float64)
            beams = np.asarray([float(r["beam_area_um2"]) for r in flake_records], dtype=np.float64)
            median_area = float(np.median(areas))
            mean_beam = float(np.mean(beams))
            touching = sum(
                1
                for r in flake_records
                if bool(
                    r.get(
                        "is_touching_terrace",
                        float(r.get("terrace_clearance_um", 1e9)) <= self.touching_dist_um,
                    )
                )
            )
            k3_ready = sum(
                1 for r in flake_records if int(r.get("k_landmarks", 0)) >= 3
            )
            touching_rate = float(touching / total_1l)
            k3_rate = float(k3_ready / total_1l)
        else:
            median_area = 0.0
            mean_beam = 0.0
            touching_rate = 0.0
            k3_rate = 0.0

        return BatchYieldSummary(
            batch_name=str(batch_name),
            n_tiles=n_tiles_i,
            total_1L_flakes=int(total_1l),
            usable_1L_flakes=int(usable_1l),
            yield_1L_per_100_tiles=yield_1l,
            usable_1L_per_100_tiles=usable_yield,
            usable_ci95_low=ci_lo,
            usable_ci95_high=ci_hi,
            median_area_um2=median_area,
            mean_beam_area_um2=mean_beam,
            touching_terrace_rate=touching_rate,
            k3_reloc_ready_rate=k3_rate,
        )

    def compare_batches_kruskal(
        self, batch_tile_counts: dict[str, np.ndarray]
    ) -> RecipeComparisonResult:
        """Run Kruskal-Wallis H-test across >= 3 batches of per-tile usable 1L counts."""
        if len(batch_tile_counts) < 2:
            raise ValueError("Kruskal-Wallis comparison requires at least 2 batches.")
        names = list(batch_tile_counts.keys())
        arrays = [np.asarray(batch_tile_counts[n], dtype=np.float64).ravel() for n in names]
        means = {n: float(np.mean(a) * 100.0) if a.size else 0.0 for n, a in zip(names, arrays)}

        # Handle degenerate all-identical arrays cleanly
        stacked = np.concatenate(arrays) if arrays else np.array([], dtype=np.float64)
        if stacked.size == 0 or np.all(stacked == stacked[0]):
            stat, p_val = 0.0, 1.0
        else:
            res = stats.kruskal(*arrays)
            stat = float(res.statistic)
            p_val = float(res.pvalue)

        best_batch = max(means, key=lambda k: means[k])
        min_mean = min(means.values())
        uplift_pct = (
            float(100.0 * (means[best_batch] - min_mean) / min_mean)
            if min_mean > 1e-9
            else 0.0
        )
        return RecipeComparisonResult(
            test_name="Kruskal-Wallis",
            statistic=stat,
            p_value=p_val,
            effect_size_cliffs_delta=None,
            best_batch=best_batch,
            uplift_pct=uplift_pct,
        )

    def compare_pair_mannwhitney(
        self,
        name_a: str,
        counts_a: np.ndarray,
        name_b: str,
        counts_b: np.ndarray,
    ) -> RecipeComparisonResult:
        """Run two-sided Mann-Whitney U test + exact Cliff's delta between two batches."""
        a = np.asarray(counts_a, dtype=np.float64).ravel()
        b = np.asarray(counts_b, dtype=np.float64).ravel()
        res = stats.mannwhitneyu(a, b, alternative="two-sided")
        delta = cliffs_delta(a, b)
        mean_a = float(np.mean(a) * 100.0) if a.size else 0.0
        mean_b = float(np.mean(b) * 100.0) if b.size else 0.0
        if mean_a >= mean_b:
            best, lo, hi = name_a, mean_b, mean_a
        else:
            best, lo, hi = name_b, mean_a, mean_b
        uplift_pct = float(100.0 * (hi - lo) / lo) if lo > 1e-9 else 0.0
        return RecipeComparisonResult(
            test_name="Mann-Whitney U",
            statistic=float(res.statistic),
            p_value=float(res.pvalue),
            effect_size_cliffs_delta=delta,
            best_batch=best,
            uplift_pct=uplift_pct,
        )

    @staticmethod
    def spearman_process_correlation(
        param_values: Sequence[float] | np.ndarray,
        yield_values: Sequence[float] | np.ndarray,
    ) -> dict[str, float]:
        """Compute Spearman rank correlation between a continuous process parameter and yield."""
        x = np.asarray(param_values, dtype=np.float64).ravel()
        y = np.asarray(yield_values, dtype=np.float64).ravel()
        res = stats.spearmanr(x, y)
        return {
            "rho": float(res.statistic),
            "p_value": float(res.pvalue),
        }

    def export_flake_catalog_csv(
        self,
        records: list[dict[str, Any]],
        output_path: Path | str,
        fieldnames: list[str] | None = None,
    ) -> Path:
        """Write per-flake catalog CSV with explicit pixel_size_source provenance."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        enriched = []
        for r in records:
            row = dict(r)
            row.setdefault("pixel_size_source", self.pixel_size_source)
            enriched.append(row)

        if fieldnames is None:
            if enriched:
                fieldnames = list(enriched[0].keys())
            else:
                fieldnames = ["tile_id", "flake_id", "pixel_size_source"]

        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for row in enriched:
                writer.writerow(row)
        return out

    @staticmethod
    def export_json(payload: dict[str, Any], output_path: Path | str) -> Path:
        """Write JSON safely, converting dataclasses if present."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        def _default(obj: Any) -> Any:
            if hasattr(obj, "__dataclass_fields__"):
                return asdict(obj)
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, Path):
                return str(obj)
            raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

        out.write_text(json.dumps(payload, indent=2, default=_default), encoding="utf-8")
        return out
