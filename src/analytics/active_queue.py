"""Layer 4B: Active Raman/AFM verification queue prioritizing device yield & model uncertainty."""

from __future__ import annotations

import copy
import csv
import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TERRACE_PROFILE = REPO_ROOT / "weights" / "terrace" / "terrace_profile_graphene_h.json"


@dataclass
class VerificationCandidate:
    """Candidate 1-Layer flake scored for Raman/AFM verification prioritization."""

    tile_id: str
    flake_id: int
    usability_score: float
    cleanliness_score: float
    beam_area_um2: float
    corbino_diameter_um: float
    is_device_usable: bool
    k_landmarks: int
    relocalization_ready: bool
    mahalanobis_1L_dist: float
    detector_disagreement: float
    uncertainty_score: float
    gt_1L_purity: float
    gt_bleed_ratio: float
    queue_role: str = "unassigned"
    priority_rank: int = 0


class ActiveVerificationQueue:
    """Hybrid exploitation/exploration queue for budget-limited Raman/AFM verification."""

    def __init__(
        self,
        profile_path: Path | str = DEFAULT_TERRACE_PROFILE,
        mh_norm_ref: float = 5.0,
        exploit_fraction: float = 0.60,
        pixel_size_source: str = "nominal_0.25um_px",
    ) -> None:
        self.profile_path = Path(profile_path)
        if not self.profile_path.is_file():
            raise FileNotFoundError(f"Terrace 1L contrast profile not found: {self.profile_path}")
        profile = json.loads(self.profile_path.read_text(encoding="utf-8"))
        self.mean_1l = np.asarray(profile["mean_rgb"], dtype=np.float64)
        self.cov_1l = np.asarray(profile["cov_rgb"], dtype=np.float64)
        self.inv_cov_1l = np.linalg.inv(self.cov_1l)
        self.mh_norm_ref = float(mh_norm_ref)
        self.exploit_fraction = float(np.clip(exploit_fraction, 0.0, 1.0))
        self.pixel_size_source = str(pixel_size_source)

    def compute_mahalanobis_1L(self, mean_contrast_rgb: Sequence[float] | np.ndarray) -> float:
        """Compute Mahalanobis distance of signed RGB contrast to calibrated 1L Gaussian."""
        diff = np.asarray(mean_contrast_rgb, dtype=np.float64) - self.mean_1l
        quad = float(diff @ self.inv_cov_1l @ diff)
        return math.sqrt(max(quad, 0.0))

    def compute_uncertainty(
        self,
        mahalanobis_1L_dist: float,
        detector_disagreement: float,
    ) -> float:
        """Combine normalized Mahalanobis 1L distance and cross-detector disagreement into [0, 1]."""
        mh_norm = float(np.clip(mahalanobis_1L_dist / max(self.mh_norm_ref, 1e-6), 0.0, 1.0))
        disagree = float(np.clip(detector_disagreement, 0.0, 1.0))
        return float(np.clip(0.5 * mh_norm + 0.5 * disagree, 0.0, 1.0))

    @staticmethod
    def _candidate_key(c: VerificationCandidate) -> tuple[str, int]:
        return (c.tile_id, int(c.flake_id))

    def select(
        self,
        candidates: list[VerificationCandidate],
        budget: int,
        policy: str = "hybrid_active",
        rng: np.random.Generator | None = None,
    ) -> list[VerificationCandidate]:
        """Select up to `budget` deduplicated candidates under the requested queue policy."""
        b = min(max(0, int(budget)), len(candidates))
        if b == 0:
            return []

        if policy == "random":
            gen = rng if rng is not None else np.random.default_rng(42)
            idx = gen.choice(len(candidates), size=b, replace=False)
            out: list[VerificationCandidate] = []
            for rank, i in enumerate(idx, start=1):
                c = copy.copy(candidates[int(i)])
                c.queue_role = "random"
                c.priority_rank = rank
                out.append(c)
            return out

        if policy == "exploitation":
            ranked = sorted(
                candidates,
                key=lambda c: (-c.usability_score, not c.relocalization_ready, -c.beam_area_um2),
            )
            out = []
            for rank, c0 in enumerate(ranked[:b], start=1):
                c = copy.copy(c0)
                c.queue_role = "exploit_device"
                c.priority_rank = rank
                out.append(c)
            return out

        if policy == "hybrid_active":
            n_exploit = int(round(self.exploit_fraction * b))
            n_exploit = min(max(n_exploit, 0), b)
            n_explore = b - n_exploit

            # Prioritize device-usable & K>=3 relocalization-ready flakes for exploitation
            exploit_pool = sorted(
                candidates,
                key=lambda c: (
                    not c.is_device_usable,
                    not c.relocalization_ready,
                    -c.usability_score,
                    -c.beam_area_um2,
                ),
            )
            explore_pool = sorted(
                candidates,
                key=lambda c: (
                    -c.uncertainty_score,
                    -c.detector_disagreement,
                    -c.mahalanobis_1L_dist,
                ),
            )

            chosen: list[VerificationCandidate] = []
            seen: set[tuple[str, int]] = set()

            for c0 in exploit_pool:
                if len(chosen) >= n_exploit:
                    break
                key = self._candidate_key(c0)
                if key in seen:
                    continue
                c = copy.copy(c0)
                c.queue_role = "exploit_device"
                chosen.append(c)
                seen.add(key)

            for c0 in explore_pool:
                if len(chosen) >= n_exploit + n_explore:
                    break
                key = self._candidate_key(c0)
                if key in seen:
                    continue
                c = copy.copy(c0)
                c.queue_role = "explore_uncertain"
                chosen.append(c)
                seen.add(key)

            # Top up if needed after deduplication
            for c0 in exploit_pool:
                if len(chosen) >= b:
                    break
                key = self._candidate_key(c0)
                if key in seen:
                    continue
                c = copy.copy(c0)
                c.queue_role = "exploit_device"
                chosen.append(c)
                seen.add(key)

            for rank, c in enumerate(chosen, start=1):
                c.priority_rank = rank
            return chosen

        raise ValueError(f"Unknown policy '{policy}'. Expected 'random', 'exploitation', or 'hybrid_active'.")

    @staticmethod
    def is_confirmed_usable(c: VerificationCandidate) -> bool:
        """Simulated Raman/AFM oracle: true monolayer purity >= 50% and meets device spec."""
        return bool(c.gt_1L_purity >= 0.50 and c.is_device_usable)

    @staticmethod
    def is_model_error(c: VerificationCandidate) -> bool:
        """Simulated Raman/AFM oracle: false positive/impure (<50%) or >=15% terrace bleed."""
        return bool(c.gt_1L_purity < 0.50 or c.gt_bleed_ratio >= 0.15)

    def evaluate_policies(
        self,
        candidates: list[VerificationCandidate],
        budgets: Sequence[int] = (5, 10, 15, 20, 25),
        n_random_trials: int = 50,
        seed: int = 42,
        minutes_per_flake: float = 8.0,
    ) -> dict[str, Any]:
        """Evaluate random, exploitation, and hybrid_active across Raman/AFM scan budgets."""
        total_n = len(candidates)
        total_confirmed = sum(1 for c in candidates if self.is_confirmed_usable(c))
        total_errors = sum(1 for c in candidates if self.is_model_error(c))
        base_usable_rate = (total_confirmed / total_n) if total_n > 0 else 0.0

        results_by_policy: dict[str, list[dict[str, Any]]] = {
            "random": [],
            "exploitation": [],
            "hybrid_active": [],
        }

        for raw_b in budgets:
            b = min(int(raw_b), total_n)
            if b <= 0:
                continue

            # Random Monte Carlo average over n_random_trials seeds
            rand_usable_counts: list[int] = []
            rand_error_counts: list[int] = []
            for t in range(int(n_random_trials)):
                rng = np.random.default_rng(seed + t * 997 + b)
                sel = self.select(candidates, b, policy="random", rng=rng)
                rand_usable_counts.append(sum(1 for c in sel if self.is_confirmed_usable(c)))
                rand_error_counts.append(sum(1 for c in sel if self.is_model_error(c)))
            rand_u_mean = float(np.mean(rand_usable_counts))
            rand_e_mean = float(np.mean(rand_error_counts))
            results_by_policy["random"].append(
                {
                    "budget": int(b),
                    "confirmed_usable_mean": rand_u_mean,
                    "confirmed_usable_std": float(np.std(rand_usable_counts)),
                    "precision_at_b": float(rand_u_mean / b),
                    "errors_caught_mean": rand_e_mean,
                    "errors_caught_std": float(np.std(rand_error_counts)),
                    "error_discovery_rate": float(rand_e_mean / b),
                    "time_spent_min": float(b * minutes_per_flake),
                    "estimated_time_saved_min": 0.0,
                }
            )

            for pol in ("exploitation", "hybrid_active"):
                sel = self.select(candidates, b, policy=pol)
                u_cnt = sum(1 for c in sel if self.is_confirmed_usable(c))
                e_cnt = sum(1 for c in sel if self.is_model_error(c))
                # Expected scans random sampling needs to find the same u_cnt confirmed devices
                if base_usable_rate > 1e-9:
                    equiv_random_scans = u_cnt / base_usable_rate
                    time_saved = max(0.0, (equiv_random_scans - b) * minutes_per_flake)
                else:
                    time_saved = 0.0
                results_by_policy[pol].append(
                    {
                        "budget": int(b),
                        "confirmed_usable": int(u_cnt),
                        "precision_at_b": float(u_cnt / b),
                        "errors_caught": int(e_cnt),
                        "error_discovery_rate": float(e_cnt / b),
                        "n_exploit": sum(1 for c in sel if c.queue_role == "exploit_device"),
                        "n_explore": sum(1 for c in sel if c.queue_role == "explore_uncertain"),
                        "k3_reloc_ready_count": sum(1 for c in sel if c.relocalization_ready),
                        "time_spent_min": float(b * minutes_per_flake),
                        "estimated_time_saved_min": float(time_saved),
                    }
                )

        return {
            "n_candidates": int(total_n),
            "total_confirmed_usable_in_pool": int(total_confirmed),
            "total_model_errors_in_pool": int(total_errors),
            "pool_usable_rate": float(base_usable_rate),
            "pool_error_rate": float((total_errors / total_n) if total_n > 0 else 0.0),
            "minutes_per_flake": float(minutes_per_flake),
            "n_random_trials": int(n_random_trials),
            "exploit_fraction": float(self.exploit_fraction),
            "policies": results_by_policy,
        }

    def export_queue_csv(
        self,
        candidates: list[VerificationCandidate],
        output_path: Path | str,
    ) -> Path:
        """Export candidate catalog or prioritized Raman/AFM verification queue to CSV."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        cols = [f.name for f in fields(VerificationCandidate)] + ["pixel_size_source"]
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=cols)
            writer.writeheader()
            for c in candidates:
                row = asdict(c)
                row["pixel_size_source"] = self.pixel_size_source
                writer.writerow(row)
        return out
