"""Generate FIG-01: Clean horizontal 6-stage pipeline architecture diagram (docs/assets/fig01_architecture.png)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "docs" / "assets" / "fig01_architecture.png"


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(16.8, 5.7), dpi=150, facecolor="white")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 34)
    ax.axis("off")

    # Title banner
    ax.text(
        50, 31.4,
        "Flake-Metrology System Architecture — End-to-End 2D-Material Optical Pipeline",
        ha="center", va="center", fontsize=15.0, fontweight="bold", color="#0F172A",
    )
    ax.text(
        50, 29.0,
        "Material-Agnostic Architecture (Graphene & hBN)  |  Single-GPU 6 GB VRAM Safe  |  CPU-Portable via ONNX Runtime",
        ha="center", va="center", fontsize=9.4, color="#475569",
    )

    stages = [
        {
            "tag": "LAYER 0",
            "title": "Input Adapter",
            "pkg": "src/adapters/",
            "header": "#1E3A5F",
            "fill": "#EEF3F8",
            "edge": "#1E3A5F",
            "bullets": [
                "Motorized-stage tiles",
                "1200×1920 RGB uint8",
                "Material-agnostic contract",
                "(Graphene / hBN)",
                "Leakage-free manifests",
                "(H↔M/L dup audit)",
            ],
        },
        {
            "tag": "LAYER 1",
            "title": "Optical Preflight",
            "pkg": "src/preflight/",
            "header": "#0F766E",
            "fill": "#E8F5F3",
            "edge": "#0F766E",
            "bullets": [
                "2D quadratic flat-field",
                "normalization (P(x, y))",
                "Signed float32 contrast",
                "preserves neg. hBN C_B",
                "float64 focus Laplacian",
                "& saturation QC gate",
            ],
        },
        {
            "tag": "LAYER 2A",
            "title": "Pluggable Detectors",
            "pkg": "src/detectors/",
            "header": "#1D4ED8",
            "fill": "#EDF2FE",
            "edge": "#1D4ED8",
            "bullets": [
                "Unified BaseDetector:",
                "• MaskTerial (GPU)",
                "• U-Net AMP (GPU)",
                "• U-Net ONNX (CPU)",
                "• 2DMatGMM (CPU)",
                "Sequential VRAM guard",
            ],
        },
        {
            "tag": "LAYER 2B",
            "title": "Terrace Decomposer",
            "pkg": "src/terrace/",
            "header": "#B45309",
            "fill": "#FEF6EA",
            "edge": "#B45309",
            "bullets": [
                "Speck filter (≥50 px)",
                "Bimodal 1L / 2L+ GMM",
                "optical step split",
                "−61% to −98% bleed",
                "Mahalanobis gate +",
                "cleanliness score [0,1]",
            ],
        },
        {
            "tag": "LAYER 3A / 3B",
            "title": "Metrology & Reloc",
            "pkg": "src/metrology/",
            "header": "#6D28D9",
            "fill": "#F3EEFC",
            "edge": "#6D28D9",
            "bullets": [
                "Overlap tile stitcher",
                "(0.00% seam error)",
                "Max inscribed Beam",
                "& Corbino disk (L2 DT)",
                "Bulk clearance vector",
                "K≥3 Finder Cards",
            ],
        },
        {
            "tag": "LAYER 4 / 5",
            "title": "Analytics & Output",
            "pkg": "analytics/ & reporting/",
            "header": "#047857",
            "fill": "#E8F7F1",
            "edge": "#047857",
            "bullets": [
                "Bootstrap 95% CI yield",
                "Kruskal / Cliff's delta",
                "Active Raman/AFM queue",
                "(100% Prec@5/10/15)",
                "Offline HTML report",
                "+ Streamlit web app",
            ],
        },
    ]

    n = len(stages)
    box_w = 13.9
    gap = 2.15
    total_w = n * box_w + (n - 1) * gap
    start_x = (100.0 - total_w) / 2.0
    box_y = 7.4
    box_h = 18.8
    hdr_h = 4.6

    for i, stg in enumerate(stages):
        x0 = start_x + i * (box_w + gap)

        # Subtle drop shadow
        ax.add_patch(
            mpatches.FancyBboxPatch(
                (x0 + 0.25, box_y - 0.30), box_w, box_h,
                boxstyle="round,pad=0.25,rounding_size=0.9",
                facecolor="#CBD5E1", edgecolor="none", alpha=0.45, zorder=1,
            )
        )
        # Main card body
        ax.add_patch(
            mpatches.FancyBboxPatch(
                (x0, box_y), box_w, box_h,
                boxstyle="round,pad=0.25,rounding_size=0.9",
                facecolor=stg["fill"], edgecolor=stg["edge"], linewidth=1.6, zorder=2,
            )
        )
        # Colored header strip
        ax.add_patch(
            mpatches.FancyBboxPatch(
                (x0, box_y + box_h - hdr_h), box_w, hdr_h,
                boxstyle="round,pad=0.25,rounding_size=0.9",
                facecolor=stg["header"], edgecolor=stg["header"], linewidth=1.0, zorder=3,
            )
        )
        # Square off bottom edge of header strip
        ax.add_patch(
            mpatches.Rectangle(
                (x0 - 0.25, box_y + box_h - hdr_h - 0.22), box_w + 0.50, 0.95,
                facecolor=stg["header"], edgecolor="none", zorder=3,
            )
        )

        # Header text
        cx = x0 + box_w / 2.0
        ax.text(cx, box_y + box_h - 1.15, stg["tag"], ha="center", va="center", fontsize=8.0, fontweight="bold", color="#E2E8F0", zorder=4)
        ax.text(cx, box_y + box_h - 2.95, stg["title"], ha="center", va="center", fontsize=9.8, fontweight="bold", color="white", zorder=4)

        # Package badge
        ax.text(
            cx, box_y + box_h - hdr_h - 1.45, stg["pkg"],
            ha="center", va="center", fontsize=7.6, color=stg["header"], fontweight="bold",
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=stg["edge"], lw=0.7, alpha=0.95),
            zorder=4,
        )

        # Bullet lines
        y_line = box_y + box_h - hdr_h - 3.65
        for line in stg["bullets"]:
            ax.text(x0 + 0.72, y_line, line, ha="left", va="center", fontsize=8.0, color="#1E293B", zorder=4)
            y_line -= 1.82

        # Arrow to next stage
        if i < n - 1:
            ax.annotate(
                "",
                xy=(x0 + box_w + gap - 0.28, box_y + box_h / 2.0),
                xytext=(x0 + box_w + 0.28, box_y + box_h / 2.0),
                arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.35", color="#334155", lw=2.0),
                zorder=5,
            )

    # Bottom end-to-end data-flow ribbon
    rib_y = 2.0
    rib_h = 3.0
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (start_x, rib_y), total_w, rib_h,
            boxstyle="round,pad=0.2,rounding_size=0.7",
            facecolor="#0F172A", edgecolor="#0F172A", linewidth=1.0, zorder=2,
        )
    )
    ax.text(
        50, rib_y + rib_h / 2.0,
        "Raw Bright-Field RGB Tile   →   Calibrated Contrast & QC   →   Clean 1L Sub-Flakes   →   Inscribed Beam / Corbino Blueprint + K≥3 Finder Card   →   Raman Queue & Offline HTML Report",
        ha="center", va="center", fontsize=8.9, fontweight="bold", color="#F8FAFC", zorder=3,
    )

    # Footer provenance line
    ax.text(
        50, 0.75,
        "FIG-01  |  Verified on Zenodo 15765514 Real_GrapheneH/M/L & Real_hBN_Thin  |  Nominal scale 0.25 µm/px (explicit metadata fallback)  |  Zero external CDN report output",
        ha="center", va="center", fontsize=7.8, color="#64748B",
    )

    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    fig.savefig(OUT_PATH, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"Saved: {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
