"""Day 7 (Layer 3B): Marker-free constellation extraction, rigid relocalization stress test,
Top-5 cleanroom Finder Cards, and hero FIG-07 showcase card.

Outputs:
    - results/finder_cards/card_rank01_*.png .. card_rank05_*.png
    - results/finder_cards/hero_finder_card.png (FIG-07)
    - results/finder_cards/constellation_metrics.json
"""

from __future__ import annotations

import gc
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import numpy as np
import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.adapters import ZenodoMaskTerialAdapter
from src.detectors import MaskTerialDetector
from src.metrology import (
    ConstellationSignature,
    DeviceSpec,
    FlakeMetrologyReport,
    analyze_tile_metrology,
    detect_bulk_obstacle_mask,
    extract_constellation,
    relocalize_target_from_constellation,
    render_finder_card,
    resolve_pixel_size,
)
from src.preflight import OpticalPreflightGate
from src.terrace import SubFlakeTerraceDecomposer, TerraceCalibrator

SEED = 42
LAYER3A_JSON = REPO_ROOT / "results" / "metrology" / "layer3a_metrics.json"
PROFILE_PATH = REPO_ROOT / "weights" / "terrace" / "terrace_profile_graphene_h.json"
OUT_DIR = REPO_ROOT / "results" / "finder_cards"
OUT_JSON = OUT_DIR / "constellation_metrics.json"
HERO_CARD = OUT_DIR / "hero_finder_card.png"


def _wrap_angle_diff_deg(a: float, b: float) -> float:
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def _apply_rigid_2d(pts_xy: np.ndarray, theta_deg: float, tx: float, ty: float) -> np.ndarray:
    th = math.radians(theta_deg)
    c, s = math.cos(th), math.sin(th)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return (pts_xy @ rot.T) + np.array([tx, ty], dtype=np.float64)


def run_relocalization_stress_test(
    signatures: list[ConstellationSignature],
    pixel_size_um: float,
    trials_per_flake: int = 3,
    jitter_sigma_px: float = 0.5,
    n_distractors: int = 3,
    seed: int = SEED,
) -> dict[str, Any]:
    """Synthetic stage-rotation + translation + jitter + distractor relocalization stress test."""
    rng = np.random.default_rng(seed)
    trials: list[dict[str, Any]] = []

    for sig in signatures:
        if not sig.relocalization_ready:
            continue
        true_lm = np.asarray([lm.centroid_xy for lm in sig.landmarks], dtype=np.float64)
        true_tgt = np.asarray([sig.target_centroid_xy], dtype=np.float64)

        for t_idx in range(trials_per_flake):
            theta_true = float(rng.uniform(-180.0, 180.0))
            tx = float(rng.uniform(-500.0, 500.0))
            ty = float(rng.uniform(-500.0, 500.0))

            obs_true = _apply_rigid_2d(true_lm, theta_true, tx, ty)
            obs_true_noisy = obs_true + rng.normal(0.0, jitter_sigma_px, size=obs_true.shape)
            tgt_true = _apply_rigid_2d(true_tgt, theta_true, tx, ty)[0]

            # Generate 3 distractor landmarks >= 30 px away from all true landmarks
            center_obs = obs_true.mean(axis=0)
            distractors: list[np.ndarray] = []
            attempts = 0
            while len(distractors) < n_distractors and attempts < 500:
                attempts += 1
                cand = center_obs + rng.uniform(-650.0, 650.0, size=2)
                min_d = min(float(np.linalg.norm(cand - p)) for p in obs_true_noisy)
                if min_d >= 30.0:
                    if not distractors or min(float(np.linalg.norm(cand - d)) for d in distractors) >= 30.0:
                        distractors.append(cand)

            obs_all = np.vstack([obs_true_noisy] + [d[None, :] for d in distractors])
            perm = rng.permutation(obs_all.shape[0])
            obs_shuffled = obs_all[perm]

            pred_xy, fit_rmse, theta_rec = relocalize_target_from_constellation(
                sig, obs_shuffled, pixel_size_um=pixel_size_um
            )
            err_px = float(math.hypot(pred_xy[0] - tgt_true[0], pred_xy[1] - tgt_true[1]))
            err_um = err_px * pixel_size_um
            ang_err = _wrap_angle_diff_deg(theta_rec, theta_true)
            trials.append(
                {
                    "tile_id": sig.tile_id,
                    "flake_id": sig.flake_id,
                    "trial": t_idx + 1,
                    "n_landmarks": len(sig.landmarks),
                    "theta_true_deg": round(theta_true, 2),
                    "theta_rec_deg": round(theta_rec, 2),
                    "angle_err_deg": round(ang_err, 4),
                    "fit_rmse_px": round(fit_rmse, 4),
                    "target_err_px": round(err_px, 4),
                    "target_err_um": round(err_um, 4),
                    "success_under_2px": bool(err_px < 2.0),
                }
            )

    errs_px = np.array([t["target_err_px"] for t in trials], dtype=np.float64)
    errs_um = np.array([t["target_err_um"] for t in trials], dtype=np.float64)
    ang_errs = np.array([t["angle_err_deg"] for t in trials], dtype=np.float64)
    rmses = np.array([t["fit_rmse_px"] for t in trials], dtype=np.float64)
    succ = sum(1 for t in trials if t["success_under_2px"])

    def _subset_stats(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"total_trials": 0, "success_count_under_2px": 0, "success_rate_under_2px_pct": 0.0}
        ep = np.array([t["target_err_px"] for t in sub], dtype=np.float64)
        eu = np.array([t["target_err_um"] for t in sub], dtype=np.float64)
        ae = np.array([t["angle_err_deg"] for t in sub], dtype=np.float64)
        sc = sum(1 for t in sub if t["success_under_2px"])
        return {
            "total_trials": len(sub),
            "success_count_under_2px": int(sc),
            "success_rate_under_2px_pct": float(100.0 * sc / len(sub)),
            "target_err_px_mean": float(np.mean(ep)),
            "target_err_px_max": float(np.max(ep)),
            "target_err_um_mean": float(np.mean(eu)),
            "target_err_um_max": float(np.max(eu)),
            "angle_err_deg_mean": float(np.mean(ae)),
            "angle_err_deg_max": float(np.max(ae)),
        }

    k3_trials = [t for t in trials if t["n_landmarks"] >= 3]
    k2_trials = [t for t in trials if t["n_landmarks"] == 2]

    return {
        "n_flakes_tested": sum(1 for s in signatures if s.relocalization_ready),
        "trials_per_flake": trials_per_flake,
        "total_trials": len(trials),
        "jitter_sigma_px": jitter_sigma_px,
        "n_distractors": n_distractors,
        "success_count_under_2px": int(succ),
        "success_rate_under_2px_pct": float(100.0 * succ / len(trials)) if trials else 0.0,
        "target_err_px_mean": float(np.mean(errs_px)) if trials else 0.0,
        "target_err_px_median": float(np.median(errs_px)) if trials else 0.0,
        "target_err_px_max": float(np.max(errs_px)) if trials else 0.0,
        "target_err_um_mean": float(np.mean(errs_um)) if trials else 0.0,
        "target_err_um_max": float(np.max(errs_um)) if trials else 0.0,
        "angle_err_deg_mean": float(np.mean(ang_errs)) if trials else 0.0,
        "angle_err_deg_max": float(np.max(ang_errs)) if trials else 0.0,
        "fit_rmse_px_mean": float(np.mean(rmses)) if trials else 0.0,
        "by_landmark_count": {
            "K_ge_3": _subset_stats(k3_trials),
            "K_eq_2": _subset_stats(k2_trials),
        },
        "trials": trials,
    }


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    l3a = json.loads(LAYER3A_JSON.read_text(encoding="utf-8"))
    top10_meta = l3a["top_10_maskterial_l2b_candidates"]
    px_um = float(l3a.get("pixel_size_um", 0.25))
    px_src = str(l3a.get("pixel_size_source", "nominal_0.25um_px"))
    unique_tile_ids = sorted({c["tile_id"] for c in top10_meta})
    print(f"Processing {len(unique_tile_ids)} unique tiles for Top-10 candidates (scale={px_um:.2f} um/px, {px_src})...")

    adapter = ZenodoMaskTerialAdapter()
    by_id = {t.tile_id: t for t in adapter.load_scan("Real_GrapheneH", subset="test").tiles}
    gate = OpticalPreflightGate()
    profile = TerraceCalibrator.load(PROFILE_PATH)
    decomposer = SubFlakeTerraceDecomposer(profile, preflight_gate=gate)
    spec = DeviceSpec()

    # Run Layer 1 -> MaskTerial -> Layer 2B -> Layer 3A on the 8 unique tiles ONLY
    tile_cache: dict[str, dict[str, Any]] = {}
    det = MaskTerialDetector(device="cuda")
    try:
        for tid in tqdm(unique_tile_ids, desc="MaskTerial + L2B + L3A"):
            rgb = adapter.load_tile_image(by_id[tid])
            pf = gate.run(rgb)
            raw = det.predict(rgb).semantic_mask
            dec = decomposer.decompose(rgb, raw, preflight_result=pf)
            obs = detect_bulk_obstacle_mask(rgb, pf, dec.refined_mask)
            reports = analyze_tile_metrology(
                tile_id=tid,
                rgb_u8=rgb,
                clean_1L_components=dec.clean_1L_components,
                refined_mask_u8=dec.refined_mask,
                preflight_result=pf,
                pixel_size_um=px_um,
                spec=spec,
                sigma_ref=float(profile["sigma_ref"]),
                precomputed_obstacle_mask=obs,
            )
            tile_cache[tid] = {
                "rgb": rgb,
                "refined_mask": dec.refined_mask,
                "obstacle_mask": obs,
                "reports": reports,
            }
    finally:
        det.close()
        del det
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Match each Top-10 entry cleanly by tile_id + closest area_px
    matched: list[dict[str, Any]] = []
    signatures: list[ConstellationSignature] = []
    for entry in top10_meta:
        tid = entry["tile_id"]
        target_area = int(entry["area_px"])
        reps: list[FlakeMetrologyReport] = tile_cache[tid]["reports"]
        best_rep = min(
            reps,
            key=lambda r: (abs(r.area_px - target_area), abs(r.inscribed_beam.area_um2 - float(entry["beam_area_um2"]))),
        )
        area_diff = abs(best_rep.area_px - target_area) / max(target_area, 1)
        assert area_diff <= 0.05, (
            f"Rank #{entry['rank']} ({tid[:8]}): area mismatch {best_rep.area_px} vs {target_area}"
        )

        sig = extract_constellation(
            best_rep,
            tile_cache[tid]["obstacle_mask"],
            pixel_size_um=px_um,
            min_landmark_area_px=250,
            max_landmarks=3,
        )
        signatures.append(sig)
        matched.append(
            {
                "rank": int(entry["rank"]),
                "tile_id": tid,
                "report": best_rep,
                "signature": sig,
            }
        )

    # Synthetic stage-rotation relocalization stress test (3 trials x ready flakes)
    stress = run_relocalization_stress_test(signatures, pixel_size_um=px_um, trials_per_flake=3, seed=SEED)

    # Render Top-5 Finder Cards
    top5_cards: list[dict[str, Any]] = []
    for item in matched[:5]:
        rank = item["rank"]
        tid = item["tile_id"]
        card_path = OUT_DIR / f"card_rank{rank:02d}_{tid[:8]}.png"
        render_finder_card(
            rgb_u8=tile_cache[tid]["rgb"],
            refined_mask_u8=tile_cache[tid]["refined_mask"],
            bulk_obstacle_mask_u8=tile_cache[tid]["obstacle_mask"],
            flake_report=item["report"],
            constellation=item["signature"],
            output_path=card_path,
            pixel_size_um=px_um,
            pixel_size_source=px_src,
            rank_label=f"Rank #{rank}",
        )
        top5_cards.append(
            {
                "rank": rank,
                "tile_id": tid,
                "flake_id": item["report"].flake_id,
                "path": str(card_path.relative_to(REPO_ROOT)),
                "n_landmarks": len(item["signature"].landmarks),
                "max_landmark_dist_px": round(
                    max((lm.distance_px for lm in item["signature"].landmarks), default=0.0), 1
                ),
                "beam_area_um2": round(item["report"].inscribed_beam.area_um2, 2),
                "corbino_diam_um": round(item["report"].inscribed_circle.diameter_um, 2),
                "usability_score": item["report"].usability_score,
            }
        )

    # Select highest-impact showcase flake among Top-10 for Hero FIG-07:
    # Prefer PASS + 3 nearby bulk landmarks (max_dist <= 600 px), largest beam + Corbino area
    def _hero_score(item: dict[str, Any]) -> tuple[int, int, int, float]:
        rep: FlakeMetrologyReport = item["report"]
        sig: ConstellationSignature = item["signature"]
        max_d = max((lm.distance_px for lm in sig.landmarks), default=9999.0)
        return (
            1 if rep.is_device_usable else 0,
            1 if len(sig.landmarks) == 3 else 0,
            1 if max_d <= 600.0 else 0,
            float(rep.inscribed_beam.area_um2 + rep.inscribed_circle.area_um2),
        )

    hero_item = max(matched, key=_hero_score)
    hero_tid = hero_item["tile_id"]
    render_finder_card(
        rgb_u8=tile_cache[hero_tid]["rgb"],
        refined_mask_u8=tile_cache[hero_tid]["refined_mask"],
        bulk_obstacle_mask_u8=tile_cache[hero_tid]["obstacle_mask"],
        flake_report=hero_item["report"],
        constellation=hero_item["signature"],
        output_path=HERO_CARD,
        pixel_size_um=px_um,
        pixel_size_source=px_src,
        rank_label=f"FIG-07 Hero (Rank #{hero_item['rank']})",
    )

    payload = {
        "seed": SEED,
        "pixel_size_um": px_um,
        "pixel_size_source": px_src,
        "relocalization_stress_test": stress,
        "top_10_constellations": [
            {
                "rank": it["rank"],
                "tile_id": it["tile_id"],
                "flake_id": it["report"].flake_id,
                "area_um2": round(it["report"].area_um2, 2),
                "beam_area_um2": round(it["report"].inscribed_beam.area_um2, 2),
                "corbino_diam_um": round(it["report"].inscribed_circle.diameter_um, 2),
                "usability_score": it["report"].usability_score,
                "relocalization_ready": it["signature"].relocalization_ready,
                "n_landmarks": len(it["signature"].landmarks),
                "landmarks": [
                    {
                        "id": lm.landmark_id,
                        "distance_um": round(lm.distance_um, 2),
                        "bearing_deg": round(lm.bearing_deg, 1),
                        "area_um2": round(lm.area_um2, 1),
                    }
                    for lm in it["signature"].landmarks
                ],
                "pairwise_distances_um": [round(d, 2) for d in it["signature"].pairwise_distances_um],
                "internal_angles_deg": [round(a, 1) for a in it["signature"].internal_angles_deg],
            }
            for it in matched
        ],
        "top_5_finder_cards": top5_cards,
        "hero_finder_card": {
            "path": str(HERO_CARD.relative_to(REPO_ROOT)),
            "rank": hero_item["rank"],
            "tile_id": hero_tid,
            "flake_id": hero_item["report"].flake_id,
            "n_landmarks": len(hero_item["signature"].landmarks),
            "beam_L_x_W_um": [
                round(hero_item["report"].inscribed_beam.length_um, 2),
                round(hero_item["report"].inscribed_beam.width_um, 2),
            ],
            "beam_area_um2": round(hero_item["report"].inscribed_beam.area_um2, 2),
            "corbino_diam_um": round(hero_item["report"].inscribed_circle.diameter_um, 2),
            "usability_score": hero_item["report"].usability_score,
        },
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Summary tables
    print("\n### Relocalization Stress Test (Synthetic Stage Rotation + Translation + 0.5 px Jitter + 3 Distractors)")
    print("| Subset | Trials | `<2.0 px` Success | Mean Err (px / um) | Max Err (px / um) | Mean Ang Err | Max Ang Err |")
    print("| :--- | ---: | ---: | :---: | :---: | ---: | ---: |")
    print(
        f"| All (`K>=2`) | {stress['total_trials']} | "
        f"{stress['success_count_under_2px']}/{stress['total_trials']} ({stress['success_rate_under_2px_pct']:.1f}%) | "
        f"{stress['target_err_px_mean']:.3f} px / {stress['target_err_um_mean']:.3f} um | "
        f"{stress['target_err_px_max']:.3f} px / {stress['target_err_um_max']:.3f} um | "
        f"{stress['angle_err_deg_mean']:.3f} deg | {stress['angle_err_deg_max']:.3f} deg |"
    )
    for key, lbl in [("K_ge_3", "`K=3` (triangle)"), ("K_eq_2", "`K=2` (pair, 180-deg swap)")]:
        sub = stress["by_landmark_count"][key]
        if sub["total_trials"] > 0:
            print(
                f"| {lbl} | {sub['total_trials']} | "
                f"**{sub['success_count_under_2px']}/{sub['total_trials']} ({sub['success_rate_under_2px_pct']:.1f}%)** | "
                f"{sub['target_err_px_mean']:.3f} px / {sub['target_err_um_mean']:.3f} um | "
                f"{sub['target_err_px_max']:.3f} px / {sub['target_err_um_max']:.3f} um | "
                f"{sub['angle_err_deg_mean']:.3f} deg | {sub['angle_err_deg_max']:.3f} deg |"
            )

    print("\n### Top-5 Cleanroom Finder Cards Generated")
    print("| Rank | Tile | Landmarks | Max LM Dist (px) | Beam Area (um^2) | Corb D (um) | Usability | File |")
    print("| ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- |")
    for c in top5_cards:
        print(
            f"| {c['rank']} | `{c['tile_id'][:10]}` | {c['n_landmarks']} | {c['max_landmark_dist_px']:.1f} | "
            f"{c['beam_area_um2']:.1f} | {c['corbino_diam_um']:.1f} | {c['usability_score']:.1f} | `{Path(c['path']).name}` |"
        )

    print(
        f"\nHero Card (FIG-07): {HERO_CARD}\n"
        f"  Rank #{hero_item['rank']} | Tile `{hero_tid[:12]}` | "
        f"{len(hero_item['signature'].landmarks)} landmarks | "
        f"Beam {hero_item['report'].inscribed_beam.length_um:.2f}x{hero_item['report'].inscribed_beam.width_um:.2f} um | "
        f"Corbino D={hero_item['report'].inscribed_circle.diameter_um:.2f} um | "
        f"Usability {hero_item['report'].usability_score:.1f}"
    )
    print(f"Saved JSON: {OUT_JSON}")


if __name__ == "__main__":
    main()
