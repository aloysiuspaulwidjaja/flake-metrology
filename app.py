"""Interactive Streamlit demo for the end-to-end 2D-material optical metrology pipeline.

Launch:
    .\\.venv\\Scripts\\python.exe -m streamlit run app.py

VRAM safety (6 GB laptop GPUs):
    - OnnxUnetFlakeDetector (CPU, 0 MB VRAM) is cached independently.
    - At most ONE GPU detector is kept in `st.session_state`; switching detectors
      calls `prev.close()`, `gc.collect()`, and `torch.cuda.empty_cache()` first.
"""

from __future__ import annotations

import gc
import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.detectors import (
    BaseDetector,
    MaskTerialDetector,
    OnnxUnetFlakeDetector,
    UnetFlakeDetector,
)
from src.metrology import (
    DeviceSpec,
    analyze_tile_metrology,
    detect_bulk_obstacle_mask,
    extract_constellation,
    render_finder_card,
)
from src.preflight import OpticalPreflightGate
from src.terrace import SubFlakeTerraceDecomposer

SAMPLE_DIR = REPO_ROOT / "data" / "raw" / "graphene" / "Real_GrapheneH" / "test_images"
CURATED_STEMS = [
    "167ba62c-356d-41c2-92e4-c17746b5250b",
    "624596f0-fc0e-4ce3-b65e-1c2ebf84f884",
    "7ffd8358-dbfa-4802-9586-d2e11437c8ab",
    "2a92a44d-7f45-4848-8060-99bce131181a",
    "007a8d19-6a10-4613-86f2-12016de858e7",
]
UNET_ONNX_PATH = REPO_ROOT / "weights" / "unet" / "unet_graphene.onnx"
UNET_PT_PATH = REPO_ROOT / "weights" / "unet" / "best.pth"
TERRACE_PROFILE_PATH = REPO_ROOT / "weights" / "terrace" / "terrace_profile_graphene_h.json"
REF_BG_RGB_GRAPHENE_H = np.array([114.51296997, 105.30352783, 163.24285889], dtype=np.float32)

CLASS_COLORS_RGB = {
    1: (0, 229, 255),
    2: (255, 214, 0),
    3: (255, 109, 0),
    4: (255, 23, 68),
}


def _release_gpu_detector() -> None:
    prev = st.session_state.pop("active_gpu_detector", None)
    st.session_state.pop("active_gpu_name", None)
    if prev is not None:
        try:
            prev.close()
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _get_detector(choice: str) -> BaseDetector:
    """Return requested detector while guaranteeing <= 1 GPU model in VRAM."""
    if choice == "U-Net ONNX — CPU (Portable)":
        if "active_gpu_detector" in st.session_state:
            _release_gpu_detector()
        det = st.session_state.get("onnx_detector")
        if det is None:
            det = OnnxUnetFlakeDetector(UNET_ONNX_PATH)
            st.session_state["onnx_detector"] = det
        return det

    if st.session_state.get("active_gpu_name") == choice and st.session_state.get("active_gpu_detector") is not None:
        return st.session_state["active_gpu_detector"]

    _release_gpu_detector()
    if choice == "U-Net — GPU (Fast)":
        det = UnetFlakeDetector(UNET_PT_PATH, device="cuda", use_amp=True)
    elif choice == "MaskTerial — GPU (Highest Accuracy)":
        det = MaskTerialDetector(device="cuda")
    else:
        raise ValueError(f"Unsupported detector choice: {choice}")

    st.session_state["active_gpu_name"] = choice
    st.session_state["active_gpu_detector"] = det
    return det


def _flat_field_normalize(rgb_u8: np.ndarray, bg_plane: np.ndarray) -> np.ndarray:
    norm = (rgb_u8.astype(np.float32) / np.maximum(bg_plane.astype(np.float32), 1.0)) * REF_BG_RGB_GRAPHENE_H.reshape(1, 1, 3)
    return np.clip(norm, 0.0, 255.0).astype(np.uint8)


def _render_overlay_figure(
    rgb_u8: np.ndarray, refined_mask: np.ndarray, reports: list[Any]
) -> plt.Figure:
    overlay = rgb_u8.astype(np.float32).copy()
    for cid, col in CLASS_COLORS_RGB.items():
        m = refined_mask == cid
        if np.any(m):
            overlay[m] = 0.62 * overlay[m] + 0.38 * np.asarray(col, dtype=np.float32)
    overlay_u8 = np.clip(overlay, 0, 255).astype(np.uint8)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=120)
    axes[0].imshow(rgb_u8)
    axes[0].set_title("Raw RGB Optical Tile", fontsize=11, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(overlay_u8)
    for rep in reports:
        beam = rep.inscribed_beam
        if beam.corners_xy:
            pts = np.asarray(beam.corners_xy, dtype=np.float64)
            axes[1].add_patch(mpatches.Polygon(pts, closed=True, facecolor="none", edgecolor="#76FF03", lw=2.0, zorder=5))
        circ = rep.inscribed_circle
        if circ.radius_px > 0.5:
            axes[1].add_patch(
                mpatches.Circle(circ.center_xy, radius=circ.radius_px, facecolor="none", edgecolor="#FF4081", ls="--", lw=1.7, zorder=6)
            )
        if rep.bulk_clearance_vector_xy is not None:
            (sx, sy), (ex, ey) = rep.bulk_clearance_vector_xy
            axes[1].annotate("", xy=(ex, ey), xytext=(sx, sy), arrowprops=dict(arrowstyle="<->", color="#FFEA00", lw=1.4), zorder=6)
        axes[1].text(
            rep.centroid_xy[0], rep.centroid_xy[1], f"#{rep.flake_id}",
            color="white", fontsize=8, fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#006064", edgecolor="none", alpha=0.8),
            zorder=7,
        )
    axes[1].set_title("Refined Mask + Beam / Corbino / Bulk Clearance", fontsize=11, fontweight="bold")
    axes[1].axis("off")
    fig.tight_layout()
    return fig


def _render_contrast_figure(contrast_map: np.ndarray) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.1), dpi=120)
    norm = mcolors.TwoSlopeNorm(vmin=-0.25, vcenter=0.0, vmax=0.25)
    titles = [
        "Red Contrast C_R",
        "Green Contrast C_G",
        "Blue Contrast C_B (<0 = brighter hBN)",
    ]
    im = None
    for i, ax in enumerate(axes):
        im = ax.imshow(contrast_map[:, :, i], cmap="RdBu_r", norm=norm)
        ax.set_title(titles[i], fontsize=10, fontweight="bold")
        ax.axis("off")
    if im is not None:
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.82, label="Signed Contrast C = (bg - img) / bg")
    fig.tight_layout()
    return fig


def main() -> None:
    st.set_page_config(page_title="Flake-Metrology Demo", layout="wide")
    st.title("2D-Material Optical Metrology Pipeline")
    st.caption("Machine learning optical metrology and cleanroom device triage for 2D materials (graphene, hBN).")

    # --- Sidebar Controls ---
    st.sidebar.header("Pipeline Controls")
    has_samples = SAMPLE_DIR.is_dir() and any(SAMPLE_DIR.iterdir())
    src_options = ["Upload PNG / JPG"] if not has_samples else ["Sample Tile (Real_GrapheneH)", "Upload PNG / JPG"]
    src_mode = st.sidebar.radio("Image Source", src_options, index=0)

    rgb_u8: np.ndarray | None = None
    tile_id = "uploaded_tile"

    if src_mode == "Sample Tile (Real_GrapheneH)" and has_samples:
        all_files = sorted(p for p in SAMPLE_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        by_stem = {p.stem: p for p in all_files}
        curated = [by_stem[s] for s in CURATED_STEMS if s in by_stem]
        others = [p for p in all_files if p.stem not in set(CURATED_STEMS)][:45]
        choices = curated + others
        labels = [f"{p.stem[:12]}.. ({'curated' if p.stem in CURATED_STEMS else 'sample'})" for p in choices]
        sel_idx = st.sidebar.selectbox("Select Tile", range(len(choices)), format_func=lambda i: labels[i])
        sel_path = choices[sel_idx]
        bgr = cv2.imread(str(sel_path), cv2.IMREAD_COLOR)
        if bgr is not None:
            rgb_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            tile_id = sel_path.stem
    else:
        uploaded = st.sidebar.file_uploader("Upload Optical Microscope Tile", type=["png", "jpg", "jpeg"])
        if uploaded is not None:
            file_bytes = np.frombuffer(uploaded.read(), dtype=np.uint8)
            bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            if bgr is not None:
                rgb_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                tile_id = Path(uploaded.name).stem

    det_options = ["U-Net ONNX — CPU (Portable)"]
    if torch.cuda.is_available():
        det_options.extend(["U-Net — GPU (Fast)", "MaskTerial — GPU (Highest Accuracy)"])
    det_choice = st.sidebar.selectbox(
        "Detector (Layer 2A)",
        det_options,
        index=0,
        help="Choose the flake segmentation model; switching GPU models automatically frees video memory first.",
    )

    use_l1_norm = st.sidebar.toggle(
        "Layer 1 Flat-Field Normalization",
        value=False,
        help="Evens out microscope vignetting and lamp color shifts before detection so models transfer better across setups.",
    )
    use_l2b = st.sidebar.toggle(
        "Layer 2B Terrace Decomposition",
        value=True,
        help="Splits attached thicker bilayer or multilayer terraces off monolayer regions and removes small dust specks.",
    )
    pixel_size_um = st.sidebar.number_input(
        "Pixel Scale (µm/px)",
        min_value=0.05,
        max_value=2.0,
        value=0.25,
        step=0.05,
        help="Physical microscope calibration converting image pixels into micrometers for device sizing and clearances.",
    )

    st.sidebar.subheader("DeviceSpec Thresholds")
    min_beam_l = st.sidebar.slider(
        "Min Beam Length (µm)",
        1.0,
        15.0,
        4.0,
        0.5,
        help="Minimum length of a clean monolayer rectangle required to pattern a suspended beam or Hall bar.",
    )
    min_beam_w = st.sidebar.slider(
        "Min Beam Width (µm)",
        0.5,
        8.0,
        1.5,
        0.25,
        help="Minimum width of a clean monolayer rectangle required for reliable device fabrication and contacts.",
    )
    min_corb_d = st.sidebar.slider(
        "Min Corbino Diameter (µm)",
        1.0,
        15.0,
        4.0,
        0.5,
        help="Minimum diameter of an obstacle-free circular monolayer region for a Corbino disk device.",
    )
    min_bulk_c = st.sidebar.slider(
        "Min Bulk Clearance (µm)",
        0.5,
        10.0,
        2.0,
        0.5,
        help="Minimum safe distance from the patterned device footprint to thick graphite chunks or debris.",
    )

    if rgb_u8 is None:
        st.info("Select a sample tile or upload a PNG/JPG optical microscope image in the sidebar to begin.")
        return

    spec = DeviceSpec(
        min_beam_length_um=float(min_beam_l),
        min_beam_width_um=float(min_beam_w),
        min_corbino_diameter_um=float(min_corb_d),
        min_bulk_clearance_um=float(min_bulk_c),
    )

    with st.spinner(f"Running Layers 1 → 3B with {det_choice}..."):
        gate = OpticalPreflightGate()
        pf = gate.run(rgb_u8)
        rgb_for_det = _flat_field_normalize(rgb_u8, pf.bg_plane) if use_l1_norm else rgb_u8

        det = _get_detector(det_choice)
        det_res = det.predict(rgb_for_det)

        if use_l2b and TERRACE_PROFILE_PATH.is_file():
            decomposer = SubFlakeTerraceDecomposer.from_profile_path(TERRACE_PROFILE_PATH, preflight_gate=gate)
            decomp = decomposer.decompose(rgb_u8, det_res.semantic_mask, preflight_result=pf)
            refined_mask = decomp.refined_mask
            clean_comps = decomp.clean_1L_components
        else:
            refined_mask = det_res.semantic_mask
            clean_comps = None

        bulk_mask = detect_bulk_obstacle_mask(rgb_u8, pf, refined_mask, min_obstacle_area_px=50)
        reports = analyze_tile_metrology(
            tile_id=tile_id,
            rgb_u8=rgb_u8,
            clean_1L_components=clean_comps,
            refined_mask_u8=refined_mask,
            preflight_result=pf,
            pixel_size_um=float(pixel_size_um),
            spec=spec,
            min_area_px=50,
            precomputed_obstacle_mask=bulk_mask,
        )

    tab1, tab2, tab3 = st.tabs([
        "1. Detection & Geometry Overlay",
        "2. 3-Zoom Constellation Finder Card",
        "3. Layer 1 Optical Contrast Diagnostics",
    ])

    with tab1:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Detected 1L Flakes", len(reports))
        c2.metric("Device-Usable 1L", sum(1 for r in reports if r.is_device_usable))
        c3.metric("Detector Latency", f"{det_res.latency_ms:.1f} ms")
        c4.metric("Focus Sharpness", f"{pf.focus_score:.1f}", "OK" if pf.focus_ok else "LOW")

        ov_fig = _render_overlay_figure(rgb_u8, refined_mask, reports)
        st.pyplot(ov_fig)
        plt.close(ov_fig)

        if reports:
            df = pd.DataFrame([
                {
                    "Flake": f"#{r.flake_id}",
                    "Usability": r.usability_score,
                    "Cleanliness": round(r.cleanliness_score, 3),
                    "Area (µm²)": round(r.area_um2, 1),
                    "Beam L×W (µm)": f"{r.inscribed_beam.length_um:.2f} × {r.inscribed_beam.width_um:.2f}",
                    "Corbino D (µm)": round(r.inscribed_circle.diameter_um, 2),
                    "Bulk Clr (µm)": round(r.bulk_clearance_um, 1),
                    "Spec": "PASS" if r.is_device_usable else "FAIL",
                }
                for r in reports
            ])
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info("No 1-Layer flakes (≥ 50 px) detected on this tile with the current configuration.")

    with tab2:
        if not reports:
            st.info("No 1-Layer flakes available to render a Finder Card.")
        else:
            f_idx = st.selectbox(
                "Select Flake for Finder Card",
                range(len(reports)),
                format_func=lambda i: f"Flake #{reports[i].flake_id} — Usability {reports[i].usability_score:.1f} ({'PASS' if reports[i].is_device_usable else 'FAIL'})",
            )
            rep = reports[f_idx]
            const = extract_constellation(rep, bulk_mask, pixel_size_um=float(pixel_size_um))
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                tmp_path = Path(tmp.name)
            try:
                render_finder_card(
                    rgb_u8=rgb_u8,
                    refined_mask_u8=refined_mask,
                    bulk_obstacle_mask_u8=bulk_mask,
                    flake_report=rep,
                    constellation=const,
                    output_path=tmp_path,
                    pixel_size_um=float(pixel_size_um),
                    pixel_size_source="interactive_ui",
                    rank_label=f"Flake #{rep.flake_id}",
                )
                card_bytes = tmp_path.read_bytes()
            finally:
                if tmp_path.is_file():
                    tmp_path.unlink()
            st.image(card_bytes, caption=f"3-Zoom Finder Card — {tile_id[:12]}.. Flake #{rep.flake_id} (K={len(const.landmarks)} landmarks)")
            st.download_button(
                "Download Finder Card PNG",
                data=card_bytes,
                file_name=f"finder_card_{tile_id[:10]}_f{rep.flake_id}.png",
                mime="image/png",
            )

    with tab3:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Focus (Laplacian var)", f"{pf.focus_score:.1f}", "PASS" if pf.focus_ok else "WARN")
        m2.metric("Vignetting (Before)", f"{pf.vignetting_before_pct:.2f}%")
        m3.metric("Vignetting (After L1)", f"{pf.vignetting_after_pct:.2f}%")
        m4.metric("Clipped Pixels", f"{pf.clipped_fraction * 100:.2f}%", "OK" if pf.saturation_ok else "SAT")
        c_fig = _render_contrast_figure(pf.contrast_map)
        st.pyplot(c_fig)
        plt.close(c_fig)


if __name__ == "__main__":
    main()
