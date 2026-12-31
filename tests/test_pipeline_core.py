"""Self-contained CPU-only pytest verification suite for flake-metrology core layers.

Zero dependency on data/raw/ or weights/ — passes cleanly on any fresh clone in < 15 s.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.analytics import ActiveVerificationQueue, VerificationCandidate, YieldAnalyzer, cliffs_delta
from src.metrology.constellation import (
    BulkLandmark,
    ConstellationSignature,
    _fit_proper_rigid_2d,
    relocalize_target_from_constellation,
)
from src.metrology.geometry import compute_max_inscribed_circle, compute_max_inscribed_rectangle
from src.metrology.stitcher import OverlapTileStitcher, TilePlacement
from src.preflight import OpticalPreflightGate
from src.reporting import generate_chip_report_html


def test_preflight_signed_contrast_preserves_negative_hbn() -> None:
    h, w = 240, 320
    rgb = np.full((h, w, 3), (120, 110, 150), dtype=np.uint8)
    # Bright thin-hBN patch: Red/Green slightly darker, Blue substantially brighter than substrate
    rgb[90:150, 120:200] = (108, 102, 185)

    res = OpticalPreflightGate().run(rgb)
    assert res.contrast_map.dtype == np.float32
    assert res.focus_score >= 0.0 and math.isfinite(res.focus_score)

    patch_b = res.contrast_map[95:145, 125:195, 2]
    patch_r = res.contrast_map[95:145, 125:195, 0]
    assert float(np.median(patch_b)) < -0.15, "Negative Blue contrast must be preserved (no uint8 underflow)"
    assert float(np.median(patch_r)) > 0.05, "Positive Red contrast expected"


def test_inscribed_geometry_exact_rectangle_and_circle() -> None:
    # 1. Exact binary disk (radius = 40 px)
    disk = np.zeros((160, 160), dtype=np.uint8)
    cv2.circle(disk, (80, 80), 40, 1, -1)
    circ = compute_max_inscribed_circle(disk, pixel_size_um=0.25)
    assert abs(circ.radius_px - 40.0) / 40.0 < 0.02

    # 2. Rotated rectangle (160 x 80 px rotated 30 deg -> exact multiple of angle_step_deg=10.0)
    canvas = np.zeros((320, 320), dtype=np.uint8)
    rect_pts = cv2.boxPoints(((160.0, 160.0), (160.0, 80.0), 30.0))
    cv2.fillConvexPoly(canvas, np.round(rect_pts).astype(np.int32), 1)
    beam = compute_max_inscribed_rectangle(canvas, pixel_size_um=0.25, angle_step_deg=10.0)
    assert abs(beam.length_px - 160.0) / 160.0 < 0.02
    assert abs(beam.width_px - 80.0) / 80.0 < 0.02
    assert beam.area_um2 > 0.0


def test_overlap_stitcher_zero_double_counting() -> None:
    h, w = 240, 320
    rng = np.random.default_rng(42)
    rgb = rng.integers(100, 125, size=(h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    # Single 100x100 px 1L square straddling the exact center seam
    mask[70:170, 110:210] = 1
    rgb[mask == 1] = np.clip(rgb[mask == 1].astype(np.int32) - 18, 0, 255).astype(np.uint8)
    contrast = np.zeros((h, w, 3), dtype=np.float32)
    contrast[mask == 1] = 0.12

    # 2x2 overlapping grid with 20% overlap
    placements = [
        TilePlacement("t00", 0, 0, rgb[0:144, 0:192], mask[0:144, 0:192], contrast[0:144, 0:192]),
        TilePlacement("t01", 128, 0, rgb[0:144, 128:320], mask[0:144, 128:320], contrast[0:144, 128:320]),
        TilePlacement("t10", 0, 96, rgb[96:240, 0:192], mask[96:240, 0:192], contrast[96:240, 0:192]),
        TilePlacement("t11", 128, 96, rgb[96:240, 128:320], mask[96:240, 128:320], contrast[96:240, 128:320]),
    ]
    res = OverlapTileStitcher(pixel_size_um=0.25, verify_phase_correlation=True).stitch(placements)
    assert res.raw_tile_1L_count == 4
    assert res.dedup_global_1L_count == 1
    assert res.flakes[0].crossed_seam is True
    assert abs(res.flakes[0].report.area_px - 10000) / 10000.0 < 0.02


def test_constellation_k3_rigid_relocalization() -> None:
    target = np.array([300.0, 240.0], dtype=np.float64)
    lm_pts = np.array([[210.0, 165.0], [415.0, 200.0], [325.0, 365.0]], dtype=np.float64)
    lms = [
        BulkLandmark(
            landmark_id=f"L{i+1}",
            centroid_xy=(float(p[0]), float(p[1])),
            area_px=600,
            area_um2=37.5,
            bbox_xyxy=(int(p[0] - 10), int(p[1] - 10), int(p[0] + 10), int(p[1] + 10)),
            distance_px=float(np.linalg.norm(target - p)),
            distance_um=float(np.linalg.norm(target - p) * 0.25),
            bearing_deg=0.0,
        )
        for i, p in enumerate(lm_pts)
    ]
    sig = ConstellationSignature(
        flake_id=1,
        tile_id="syn_tile",
        target_centroid_xy=(float(target[0]), float(target[1])),
        landmarks=lms,
        pairwise_distances_um=[],
        internal_angles_deg=[],
        relocalization_ready=True,
    )

    theta_true_deg = 67.5
    rad = math.radians(theta_true_deg)
    rot_true = np.array([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]])
    trans_true = np.array([145.0, -88.0])
    rng = np.random.default_rng(42)

    obs_true = (lm_pts @ rot_true.T) + trans_true + rng.normal(0.0, 0.3, size=lm_pts.shape)
    distractors = np.array([[50.0, 50.0], [600.0, 480.0], [180.0, 520.0]])
    observed = np.vstack([obs_true, distractors])
    rng.shuffle(observed)

    pred_xy, _rmse, rec_theta = relocalize_target_from_constellation(sig, observed)
    target_gt = (rot_true @ target) + trans_true
    err_px = float(np.linalg.norm(np.asarray(pred_xy) - target_gt))
    ang_err = abs(((rec_theta - theta_true_deg + 180.0) % 360.0) - 180.0)
    assert err_px < 2.0
    assert ang_err < 1.0

    # Verify proper rotation constraint: det(R) == +1 even on mirrored input
    lm_mirrored = lm_pts.copy()
    lm_mirrored[:, 0] *= -1.0
    rot_m, _t_m, _rmse_m, _th_m = _fit_proper_rigid_2d(lm_pts, lm_mirrored)
    assert abs(float(np.linalg.det(rot_m)) - 1.0) < 1e-6


def test_yield_analyzer_and_active_queue(tmp_path: Path) -> None:
    analyzer = YieldAnalyzer(n_bootstrap=500, seed=42)
    rng = np.random.default_rng(42)
    counts_a = rng.poisson(0.2, size=50).astype(np.float64)
    counts_b = rng.poisson(0.8, size=50).astype(np.float64)
    counts_c = rng.poisson(2.0, size=50).astype(np.float64)

    summary_c = analyzer.summarize_batch("C", n_tiles=50, flake_records=[], tile_usable_counts=counts_c)
    mean_c_100 = float(np.mean(counts_c) * 100.0)
    # Use consistent usable count sum in CI bracket check
    assert summary_c.usable_ci95_low <= mean_c_100 <= summary_c.usable_ci95_high

    kw = analyzer.compare_batches_kruskal({"A": counts_a, "B": counts_b, "C": counts_c})
    assert kw.p_value < 0.01
    assert kw.best_batch == "C"
    cd = cliffs_delta(counts_c, counts_a)
    assert 0.5 < cd <= 1.0

    # ActiveVerificationQueue with synthetic profile JSON
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(
        json.dumps({
            "mean_rgb": [0.12, 0.11, 0.04],
            "cov_rgb": [[0.001, 0.0, 0.0], [0.0, 0.001, 0.0], [0.0, 0.0, 0.001]],
        }),
        encoding="utf-8",
    )
    q = ActiveVerificationQueue(profile_path=profile_path)
    cands = [
        VerificationCandidate(
            tile_id=f"t{i}",
            flake_id=1,
            usability_score=90.0 - i * 5.0,
            cleanliness_score=0.7,
            beam_area_um2=40.0,
            corbino_diameter_um=6.0,
            is_device_usable=(i < 5),
            k_landmarks=3,
            relocalization_ready=True,
            mahalanobis_1L_dist=0.5 + i * 0.4,
            detector_disagreement=0.1 * i,
            uncertainty_score=q.compute_uncertainty(0.5 + i * 0.4, 0.1 * i),
            gt_1L_purity=0.95 if i < 5 else 0.1,
            gt_bleed_ratio=0.0,
        )
        for i in range(8)
    ]
    sel5 = q.select(cands, budget=5, policy="hybrid_active")
    assert len(sel5) == 5
    assert len({(c.tile_id, c.flake_id) for c in sel5}) == 5
    roles = {c.queue_role for c in sel5}
    assert "exploit_device" in roles and "explore_uncertain" in roles
    assert len(q.select(cands, budget=20, policy="hybrid_active")) == 8

    ev = q.evaluate_policies(cands, budgets=(4, 8), n_random_trials=10, seed=42)
    assert ev["n_candidates"] == 8
    assert len(ev["policies"]["hybrid_active"]) == 2


def test_html_report_generation(tmp_path: Path) -> None:
    card_path = tmp_path / "card1.png"
    img = np.full((60, 120, 3), (30, 180, 170), dtype=np.uint8)
    cv2.imwrite(str(card_path), img)

    out_html = tmp_path / "chip_report.html"
    generate_chip_report_html(
        output_path=out_html,
        summary_kpis={
            "tiles_scanned": 3,
            "detector": "OnnxUnet-CPU",
            "material": "graphene",
            "layer1_norm": True,
            "layer2b_enabled": True,
            "total_1L_flakes": 2,
            "usable_1L_flakes": 1,
            "k3_reloc_ready_count": 1,
            "pixel_size_um": 0.25,
            "pixel_size_source": "nominal_0.25um_px",
            "mean_latency_ms": 1200.0,
        },
        candidates=[
            {
                "priority_rank": 1,
                "queue_role": "exploit_device",
                "tile_id": "abc12345-test",
                "flake_id": 1,
                "usability_score": 88.5,
                "cleanliness_score": 0.65,
                "beam_length_um": 12.0,
                "beam_width_um": 4.5,
                "corbino_diameter_um": 6.2,
                "bulk_clearance_um": 15.0,
                "k_landmarks": 3,
                "is_device_usable": True,
            }
        ],
        finder_card_paths=[{"path": card_path, "caption": "Rank #1 Showcase"}],
        provenance={
            "cli_command": "python scripts/run_pipeline.py --detector unet_onnx",
            "config_summary": "test run",
            "device_spec": "default",
        },
    )

    assert out_html.is_file()
    content = out_html.read_text(encoding="utf-8")
    assert "data:image/png;base64," in content
    assert "abc12345-test" in content
    assert "scripts/run_pipeline.py" in content
    assert "nominal_0.25um_px" in content
    # Ensure zero external CDN <script> or <link> references
    assert not re.search(r'<(script|link)[^>]+https?://', content, flags=re.IGNORECASE)
