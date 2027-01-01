# Flake-Metrology: Machine Learning Optical Metrology for 2D Materials

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Tests](https://img.shields.io/badge/pytest-6%2F6%20passing%20CPU-brightgreen)
![License](https://img.shields.io/badge/License-MIT-teal)
![ONNX](https://img.shields.io/badge/Inference-ONNX%20CPU%20%7C%20CUDA%206GB-purple)

Flake-Metrology automates cleanroom screening of exfoliated 2D materials (graphene and hBN) from raw bright-field optical microscope tiles to fabrication-ready device blueprints. It finds clean monolayers, checks whether a usable device actually fits inside them, builds marker-free navigation maps for returning to the same flake on other tools, and prioritizes Raman/AFM verification—running on either a laptop GPU or a standard CPU.

### What It Solves in the Cleanroom

- **Automated Flake Search & Layer Triage:** Corrects uneven microscope lighting and segments mono- and few-layer flakes (graphene and hBN) using pluggable machine learning models on either a laptop GPU or pure CPU.
- **Device-Ready Geometry, Not Just Masks:** Splits attached bilayer/multilayer terraces off monolayers and computes the largest clean suspended-beam rectangle, Corbino disk, and bulk-graphite clearance for lithography.
- **Marker-Free Navigation & Raman/AFM Triage:** Generates printable 3-zoom Constellation Finder Cards using nearby bulk flakes as landmarks (`K ≥ 3`) and prioritizes which flakes to verify first on Raman/AFM.

![Hero 3-Zoom Cleanroom Finder Card](docs/assets/fig07_hero_finder_card.png)
*FIG-07 — Rank #3 showcase flake (`167ba62c-356`, `Real_GrapheneH/test`): `12.75 × 6.75 µm` inscribed beam, `D = 9.50 µm` Corbino disk, `13.3 µm` bulk-graphite clearance, `K = 3` prominent bulk landmarks, `Usability 90.0 / 100`, `SPEC PASS` (`nominal 0.25 µm/px`).*

---

## System Architecture

![Flake-Metrology 6-Stage System Architecture](docs/assets/fig01_architecture.png)

| Layer | Package | Responsibility | Verified Key Metric |
|---|---|---|---|
| **Layer 0** | `src/adapters/` | Material-agnostic `MicroscopeAdapter` contract (`ScanTile`, `ScanFolder`) + duplicate-audited manifests | `H↔M: 611` exact MD5 dupes caught & excluded |
| **Layer 1** | `src/preflight/` | 2D quadratic flat-field normalization, signed `float32` contrast (preserves negative hBN `C_B`), `float64` Laplacian focus & saturation QC | `+15.6 pts` 1L Dice on `U-Net H→L` |
| **Layer 2A** | `src/detectors/` | Unified `BaseDetector` wrapping `MaskTerial` (GPU), `U-Net AMP` (GPU), `U-Net ONNX` (CPU), and `2DMatGMM` (CPU) | `0.874` 1L Dice (GPU) · `0 MB` VRAM (ONNX CPU) |
| **Layer 2B** | `src/terrace/` | Speck filter (`≥50 px`), bimodal `1L/2L+` GMM optical split, Mahalanobis gate, and homogeneity/solidity cleanliness score | `−61%` to `−98%` 1L→2L+ terrace bleed |
| **Layer 3A/3B** | `src/metrology/` | Overlap-aware stitcher, exact inscribed Corbino circle & Numba rotated beam, bulk clearance, `K ≥ 3` rigid Kabsch Finder Cards | `0.00%` seam err · `12/12` `K=3` reloc (`0.083 µm`) |
| **Layer 4/5** | `src/analytics/`, `src/reporting/`, `app.py` | Bootstrap 95% CI yield stats, active Raman/AFM queue, offline self-contained HTML chip report & Streamlit UI | `100%` Prec@5/10/15 · `0` external CDNs |

---

## Key Verified Results

> **Leakage-free evaluation protocol:** Cross-split audit (`scripts/02_audit_duplicates.py`) detected `611` exact MD5 duplicates between `Real_GrapheneH` and `Real_GrapheneM` (`325/325` M train overlap) plus `293` stem overlaps with `Real_GrapheneL`. All cross-setup tests exclude overlapping stems using frozen manifests (`results/benchmarks/eval_manifests.json`).

### Table A — Detector Pareto Frontier & Cross-Material Benchmarks

| Detector | Dataset / Split | Device | 1L IoU | 1L Dice | 1L P / R | Macro F1 | Empty FP% | Latency (ms/tile) | Peak VRAM |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `MaskTerial` (M2F+AMM+L2) | `GrapheneH/test` (`n=480`) | RTX 3050 | **0.7762** | **0.8740** | 0.890 / 0.858 | **0.7574** | **3.7%** | 1,041.1 ± 40.4 | 5,772.9 MB |
| `U-Net GPU AMP` (ResNet18) | `GrapheneH/test` (`n=480`) | RTX 3050 | 0.4132 | 0.5848 | 0.447 / 0.847 | 0.4678 | 25.6% | **249.9 ± 19.9** | 993.4 MB |
| `U-Net ONNX` (`opset 17`) | `GrapheneH/test` (`n=100` strat.) | CPU ORT | 0.4371 | 0.6083 | 0.466 / 0.877 | 0.4865 | 23.5% | 1,226.7 ± 52.4 | **0.0 MB** |
| `2DMatGMM` (5-class + L2) | `GrapheneH/test` (`n=480`) | CPU | 0.3344 | 0.5012 | 0.343 / 0.929 | 0.6091 | 67.1% | 823.1 ± 705.4 | **0.0 MB** |
| `MaskTerial-hBN` (M2F+GMM+L2) | `Real_hBN_Thin/test` (`n=62`) | RTX 3050 | 0.3332 | 0.4999 | 0.364 / 0.800 | 0.6362 *(1–3L)* | 71.4% | 1,081.8 | 5,772.9 MB |
| `2DMatGMM-hBN` (4-class, no FP LR) | `Real_hBN_Thin/test` (`n=62`) | CPU | 0.0063 | 0.0125 | 0.006 / 0.776 | 0.2648 *(1–3L)* | 100.0% | 5,166.6 | **0.0 MB** |

*ONNX numerical parity vs. PyTorch CPU FP32 across 5 validation tiles: `max_abs_logit_diff = 1.030e-04`, `100.00000%` mask agreement.*

![Detector Accuracy vs Latency Pareto Frontier](docs/assets/fig05_detector_pareto.png)

---

### Table B — Layer 1 Flat-Field Normalization & Zero-Code `Real_hBN_Thin` Transfer

Leakage-free reference substrate RGB (`[114.51, 105.30, 163.24]`) computed strictly from the `372` `Real_GrapheneH/train` tiles (`~326–339 ms/tile` Layer 1 overhead).

| Detector | Cross-Setup Split (`n`) | 1L IoU OFF→ON (Δ) | 1L Dice OFF→ON (Δ) | Macro F1 OFF→ON (Δ) | Empty FP% OFF→ON (Δ pp) |
|---|---|---:|---:|---:|---:|
| `MaskTerial` | `H → M dedup` (`71`) | 0.6736 → 0.6887 (**+0.0151**) | 0.8050 → 0.8157 (**+0.0107**) | 0.7594 → 0.7731 (**+0.0137**) | 12.5 → 6.2 (**−6.2**) |
| `MaskTerial` | `H → L dedup300` (`300`) | 0.7573 → 0.7660 (**+0.0087**) | 0.8619 → 0.8675 (**+0.0056**) | 0.7196 → 0.7260 (**+0.0065**) | 3.4 → 2.3 (**−1.1**) |
| `U-Net GPU AMP` | `H → M dedup` (`71`) | 0.4239 → 0.4186 (−0.0053) | 0.5955 → 0.5902 (−0.0053) | 0.5327 → 0.5538 (+0.0211) | 43.8 → 50.0 (+6.2) |
| `U-Net GPU AMP` | `H → L dedup300` (`300`) | 0.4141 → 0.5894 (**+0.1753**) | 0.5857 → 0.7417 (**+0.1560**) | 0.4087 → 0.5945 (**+0.1858**) | 19.5 → 21.8 (+2.3) |

**Zero-code `Real_hBN_Thin` transfer (zero `src/` edits):** Signed `float32` contrast preserves negative Blue contrast (`C_B = (bg_B − img_B) / max(bg_B, 1.0)`) with zero `uint8` underflow: `1L med = −0.0353` (`89.3%` negative), `2L med = −0.2374` (`99.5%` neg), `3L med = −0.4284` (`99.8%` neg). End-to-end Layer 3A metrology extracted `108` detected thin-hBN flakes (`86` usable, `79.6%`, mean beam `32.7 µm²`, mean Corbino `D = 5.15 µm`, mean bulk clearance `28.9 µm`).

![Layer 1 Normalization Ablation and hBN Transfer](docs/assets/fig09_domain_shift_hbn.png)

---

### Table C — Layer 2B Terrace Decomposer & Layer 3A Inscribed Metrology (`59` Touching-1L Tiles, `75` GT Instances)

| Pipeline Variant | Total 1L | Usable 1L | GT Purity | 1L Dice | Bleed% (1L→2L+) | Merge Contam% | Mean Usable Beam (µm²) | Mean Corbino D (µm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `MaskTerial` (L2B OFF) | 80 | 50 | 84.0% | 0.7891 | 1.96% | 8.6% | 49.74 | 6.24 |
| `MaskTerial` (**L2B ON**) | 74 | 47 | **89.4%** | 0.7716 | **0.76%** *(−61.2%)* | **4.7%** *(−45.3%)* | **50.87** | **6.28** |
| `U-Net GPU AMP` (L2B OFF) | 244 | 83 | 39.8% | 0.6278 | 15.12% | 31.4% | 54.53 | 4.23 |
| `U-Net GPU AMP` (**L2B ON**) | 123 | 41 | **78.0%** *(+38.2 pts)* | **0.7206** *(+9.3 pts)* | **3.13%** *(−79.3%)* | **12.3%** *(−60.8%)* | **65.56** *(+20.2%)* | 4.14 |

- **Operating-point sweep (`mahalanobis_max ∈ [2.5, 3.5, 4.5, 6.0, ∞]`):** Disabling Stage B (`∞`, Stage C only) yields `1L IoU 0.6283`, `Bleed 0.75% (−61.7%)`, `Merge Contam 4.5% (−47.7%)`, `22` splits / `0` rejected / `28` specks—cleanly proving ~100% of the `3.7 pp` recall drop on `MaskTerial` comes from Stage C (bimodal split + opening trim).
- **Overlap-aware stitcher stress test (`2×2` grid, `15%` seam overlap):** `3/3 PASS` — `raw=4 → dedup=1` (zero double-counting) and **`0.00%` error** across area, inscribed beam area, and Corbino diameter.

![Layer 2B Terrace Decomposition Ablation](docs/assets/fig06_terrace_ablation.png)

![Layer 3A Inscribed Device Geometry Overlays](docs/assets/fig12_layer3a_geometry.png)

---

### Layer 3B Marker-Free Relocalization & Layer 4 Yield / Active Raman Queue

- **Rigid-Transform Relocalization (`18` stress-test trials: `±180°`, `±500 px`, `σ = 0.5 px`, `3` distractors):**
  - **`K = 3` triangles (`12` trials):** **`12/12 (100.0%)`** `< 2.0 px` recovery — mean error **`0.332 px (0.083 µm)`**, max `0.913 px (0.228 µm)`, mean angle error `0.052°` (max `0.141°`).
  - **`K = 2` pairs (`6` trials):** `1/6 (16.7%)` due to exact `180°` swap ambiguity, establishing **`K ≥ 3`** as a hard pipeline requirement.
- **Cross-Setup GT Yield (`min_area_px=50`, `1,000`-resample bootstrap 95% CIs):** `Real_GrapheneH` `33.8 [27.7, 40.2]` usable/100 tiles (`n=480`), `Real_GrapheneM_dedup` `22.5 [11.3, 33.8]` (`n=71`), `Real_GrapheneL_dedup300` `39.3 [29.7, 48.0]` (`n=300`); Kruskal-Wallis `H = 1.68, p = 0.433`.
- **Active Raman/AFM Queue (`H_onnx100`, `n = 46` candidates, `24` confirmed usable):** `Exploitation` achieves **`100%` Precision@5/10/15** (`5/5`, `10/10`, `15/15`), and `Hybrid Active (60/40)` reaches **`17/20 (85.0%, +100.7 min saved)`** vs. Random `10.54 ± 1.75` at `B = 20`.

![Layer 4 Cross-Setup Yield and Active Verification Queue](docs/assets/fig08_yield_and_queue.png)

---

## Interactive Demo & Offline Cleanroom Report

![Offline Cleanroom HTML Chip Report](docs/assets/demo_html_report.png)

![Interactive Streamlit Cleanroom Inspector](docs/assets/demo_streamlit_app.png)


https://github.com/user-attachments/assets/4887cf8c-44a2-4552-b69b-0af5cb08bcdd


- **Offline Static HTML Chip Report (`src/reporting/html_report.py`):** Generates a single self-contained HTML file with inline CSS, explicit `(µm)` column units, ranked Raman/AFM queue table, base64-embedded 3-zoom Finder Cards, and reproducibility footer — **zero external CDNs**.
- **Interactive Streamlit App (`app.py`):** Supports sample tiles or uploaded PNG/JPG, detector switching (`U-Net ONNX (CPU)` default, `U-Net GPU (AMP)`, `MaskTerial (GPU)`) with automatic VRAM cleanup between GPU models, Layer 1/2B toggles, `DeviceSpec` sliders, Finder Card PNG download, and signed RGB contrast heatmaps.

---

## Quickstart

### 1. Install (CPU-only runtime + tests)

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate
pip install -r requirements.txt
```

*(For GPU inference/training with `unet_gpu` or `maskterial`, install matching CUDA wheels listed in `requirements.txt`.)*

### 2. Run Self-Contained CPU Verification Suite (`< 10 s`, no data/weights required)

```bash
python -m pytest -v
```

### 3. Run End-to-End CLI (`Layers 1 → 5`)

```bash
# Pure CPU portability (0 MB VRAM, ONNX Runtime)
python scripts/run_pipeline.py \
  --input-dir data/raw/graphene/Real_GrapheneH/test_images \
  --detector unet_onnx --max-tiles 2 \
  --out-dir results/pipeline_demo_cpu

# GPU MaskTerial on curated Real_GrapheneH tiles
python scripts/run_pipeline.py \
  --input-dir data/raw/graphene/Real_GrapheneH/test_images \
  --detector maskterial \
  --tile-stems 167ba62c-356d-41c2-92e4-c17746b5250b,624596f0-fc0e-4ce3-b65e-1c2ebf84f884,7ffd8358-dbfa-4802-9586-d2e11437c8ab,2a92a44d-7f45-4848-8060-99bce131181a,007a8d19-6a10-4613-86f2-12016de858e7 \
  --out-dir results/pipeline_demo

# Zero-code hBN transfer (loads CLS_AMM_hBN_Thin via GMM head, Layer 2B defaults OFF)
python scripts/run_pipeline.py \
  --input-dir data/raw/hbn/Real_hBN_Thin/test_images \
  --material hbn --detector maskterial --max-tiles 5 \
  --out-dir results/pipeline_demo_hbn
```

Outputs saved to `--out-dir`: `chip_report.html`, `summary.json`, `flake_catalog.csv`, `raman_verification_queue.csv`, and `finder_cards/*.png`.

### 4. Launch Interactive Streamlit Demo

```bash
python -m streamlit run app.py
```

---

## Honest Limitations & Reproducibility Notes

1. **Nominal physical scale (`0.25 µm/px`):** None of the Zenodo `meta_data/*.json` files record objective magnification or physical pixel size. All micron outputs carry explicit provenance (`pixel_size_source="nominal_0.25um_px"`) until overridden via `--pixel-size-um` or microscope metadata.
2. **Marker-free relocalization boundary (`K ≥ 3`):** Two-landmark (`K = 2`) constellations suffer `180°` swap ambiguity under arbitrary rotation (`1/6` stress-test pass rate). Three non-collinear landmarks (`K ≥ 3`) are strictly enforced for unambiguous relocalization (`12/12` pass rate).
3. **Upstream cross-split leakage:** Zenodo `Real_GrapheneH/M/L` share exact/near-duplicate images across splits. All reported cross-setup benchmarks exclude overlapping stems logged in `results/eda/duplicate_audit.json`.
4. **Layer 2B recall tradeoff & Layer 4 uncertainty signal:** Stage C bimodal terrace splitting drives ~100% of the `3.7 pp` recall drop on `MaskTerial` while slashing terrace bleed by `61.7%`. In Layer 4 active error discovery, `U-Net` false negatives triggered `detector_disagreement = 1.00` on several valid `MaskTerial` flakes, so single-score `50/50` disagreement lagged Random on error catching at `B = 10–20`; `mahalanobis_1L_dist` alone separated FPs cleanly (`2.02` vs. `0.75–1.21`).
5. **Pretrained hBN classifier quirk:** Local `weights/maskterial/CLS_AMM_hBN_Thin/` stores Gaussian parameters (`contrast_dict.json`, `loc.npy`, `cov.npy`) without `model.pth`, so it must be loaded with `cls_model_type="GMM"`.

---

## Repository Structure

```text
flake-metrology/
├── app.py                        # Interactive Streamlit cleanroom inspector
├── pyproject.toml                # Package metadata & pytest configuration
├── requirements.txt              # Core CPU runtime deps (+ optional GPU notes)
├── docs/assets/                  # Curated figures for README rendering
├── src/
│   ├── adapters/                 # Layer 0: MicroscopeAdapter & Zenodo loader
│   ├── preflight/                # Layer 1: Flat-field norm, signed contrast, QC
│   ├── detectors/                # Layer 2A: BaseDetector (MaskTerial, U-Net, ONNX, GMM)
│   ├── terrace/                  # Layer 2B: Sub-flake terrace & cleanliness decomposer
│   ├── metrology/                # Layer 3A/3B: Inscribed geometry, stitcher, Finder Cards
│   ├── analytics/                # Layer 4: Bootstrap yield stats & active Raman queue
│   └── reporting/                # Layer 5: Self-contained offline HTML chip report
├── scripts/                      # EDA, training, export, ablations & run_pipeline.py CLI
└── tests/test_pipeline_core.py   # 6-test CPU-only suite (no data/weights required)
```

---

## Citations & Acknowledgments

- **MaskTerial & Zenodo 15765514 Dataset:** Uslu, J.-L., et al. *MaskTerial: A Foundation-Style Framework for 2D Material Flake Detection* (real `GrapheneH/M/L` and `hBN_Thin` splits & pretrained weights).
- **2DMatGMM:** Uslu, J.-L., et al. *An open-source robust machine learning platform for real-time detection and classification of 2D material flakes*, Machine Learning: Science and Technology (2024).
- **Core Stack:** PyTorch, `segmentation-models-pytorch`, ONNX Runtime, OpenCV, Numba, SciPy, scikit-learn, Matplotlib, Streamlit.

## License

MIT License — see [LICENSE](LICENSE).
