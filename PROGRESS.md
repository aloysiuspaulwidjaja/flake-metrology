# flake-metrology — Engineering Progress & Architecture Memory

## 1. Mission & Dual Objective
- **Goal:** Build a plug-and-play, physics-grounded 2D-material optical metrology pipeline ("graphite in, device out") bridging raw motorized microscope tiles directly to quantum-ready devices.
- **Sprint Window:** Dec 31, 2026 – Jan 10, 2027 (11 days).
- **Target 1:** Aalto AScI Project 4104 (Prof. Pertti Hakonen / Dr. Ilya Golokolenov, NANO Group / OtaNano, May 24 – Aug 15, 2027; deadline Jan 31, 2027).
- **Target 2:** Publishable conference paper (reproducible optical metrology + terrace decomposition + device-usability benchmark).
- **Shared Dashboard:** Google Sheet (FlakeMetrology — 11-Day Sprint & Benchmark Tracker).

## 2. Verified Hardware & Environment (Day 1)
- **Machine:** Lenovo LOQ | NVIDIA GeForce RTX 3050 6GB Laptop GPU (Driver 581.86, CUDA 13.0)
- **Python Env:** `C:\Projects\flake-metrology\.venv` (Python 3.12.10)
- **Core Stack:** `torch==2.5.1+cu124`, `torchvision==0.20.1+cu124`, `detectron2==0.6+2a420edpt2.5.1cu124`, `MultiScaleDeformableAttention==1.0+9b0651cpt2.5.1cu124`, `opencv-python==5.1.0`, `onnxruntime==1.32.0`, `segmentation-models-pytorch==0.6.0`, `albumentations==2.0.8`, `shapely==2.2.0`, `numba==0.68.1`, `h5py==3.16.0`, `pycocotools==2.0.11`
- **Third-Party Baselines:** `third_party/MaskTerial` (editable install `--no-deps`, MIT) & `third_party/2DMatGMM`
- **Datasets (Zenodo 15765514, verified 0 corrupt files):**
  - `data/raw/graphene/Real_GrapheneH/` (438 train / 480 test)
  - `data/raw/graphene/Real_GrapheneM/` (325 train / 357 test)
  - `data/raw/graphene/Real_GrapheneL/` (425 train / 1,362 test)
  - `data/raw/hbn/Real_hBN_Thin/` (73 train / 62 test)
- **Pretrained Weights (Zenodo 15765516):** `weights/maskterial/` (`SEG_M2F_*`, `CLS_AMM_*`, `CLS_GMM_*`, `PP_L2_material_agnostic`)

## 3. Verified Day 1 EDA Findings (`scripts/01_inspect_data.py`, `results/eda/dataset_summary.json`)
- **Resolution & Schema:** Uniform `1200x1920`, `.jpg` 3-channel `uint8` RGB images + single-channel integer `.png` masks, 100% 1:1 stem match (`0` unmatched/duplicate stems).
- **Verified COCO RLE -> PNG Mapping:** `0 = Background`, `1 = 1-Layer`, `2 = 2-Layer`, `3 = 3-Layer`, `4 = 4-Layer` (`Real_hBN_Thin`: `0–3`). Agreement: `100.00%` on H, M, hBN; `99.39%–100.00%` on L (minor boundary overlap overwrites).
- **Extreme Imbalance & Empty Tiles:**
  - Background: `99.80%–99.91%` of all pixels; `1-Layer`: `0.031%–0.064%` (`0.031%–0.046%` on graphene).
  - Empty bare-substrate tiles: `21.5% / 17.1%` (H train/test), `25.8% / 24.6%` (M), `21.2% / 28.6%` (L), `12.3% / 11.3%` (hBN).
- **Optical Domain Shift & Vignetting (test sample, `seed=42`, N=100; hBN N=55):**
  - Substrate median RGB: H `(116.0, 111.0, 169.5)`, M `(117.0, 105.0, 155.0)`, L `(116.5, 106.0, 158.5)`, hBN `(155.0, 159.0, 154.0)`.
  - Vignetting drop % (mean ± std): H `-1.17 ± 5.33%`, M `-0.35 ± 7.44%`, L `0.05 ± 8.43%`, hBN `1.57 ± 3.32%` (comparable in magnitude to 1L contrast ~9–14%).
  - Pooled `1-Layer` RGB contrast `C = (I_sub - I_flake) / max(I_sub, 1.0)`:
    - `Real_GrapheneH`: `R +0.1161 ± 0.0438`, `G +0.0882 ± 0.0467`, `B +0.0277 ± 0.0342`
    - `Real_GrapheneM`: `R +0.1376 ± 0.0504`, `G +0.1419 ± 0.0509`, `B +0.0849 ± 0.0474`
    - `Real_GrapheneL`: `R +0.1353 ± 0.0339`, `G +0.1392 ± 0.0327`, `B +0.0783 ± 0.0290`
    - `Real_hBN_Thin`: `R +0.0983 ± 0.0592`, `G +0.0806 ± 0.0482`, `B -0.0450 ± 0.0529` (negative Blue contrast deepens to `-0.2468` at 2L and `-0.4010` at 3L).
  - Focus sharpness (median Laplacian variance, IQR): H `57.2 (49.5)`, M `38.9 (47.0)`, L `26.4 (29.7)`, hBN `53.8 (39.7)`.
- **Touching-Terrace Rate (Validates Layer 2B):** On graphene test sets (`1L` within 5 px elliptical radius of any `>1L` terrace):
  - `Real_GrapheneH`: `59/170` 1L images (`34.7%`), `75/241` 1L instances (`31.1%`).
  - `Real_GrapheneM`: `40/128` 1L images (`31.2%`), `53/176` 1L instances (`30.1%`).
  - `Real_GrapheneL`: `200/538` 1L images (`37.2%`), `298/962` all 1L instances (`31.0%`) / `281/916` `>=100 px` instances (`30.7%`).
- **Data Anomalies Flagged for Day 2+:**
  - `Real_GrapheneL` contains `1 px` mask fragments (min area is `333–360 px` in H/M/hBN).
  - Exact matching max component areas across splits (`143,821 px` in `H/train 3L` & `M/test 3L`; `53,444 px` in `H/test 4L` & `M/test 4L`) flag likely cross-split H/M overlap.

## 4. Non-Negotiable Engineering Guardrails
1. **OpenCV 5.1.0 Laplacian:** Always cast grayscale to `np.float64` before `cv2.Laplacian(..., cv2.CV_64F)` (OpenCV 5.1.0 rejects `CV_32F -> CV_64F`).
2. **Signed Float32 RGB Contrast:** Always convert `BGR -> RGB` and cast to `np.float32` before subtraction (prevents `uint8` underflow & preserves negative Blue contrast on hBN).
3. **MaskTerial Contract:** `MaskTerial.predict(...)` expects **`BGR uint8`** `(H, W, 3)` and returns `list[Flake]` with string `thickness` `"1".."4"` mapped directly to semantic mask IDs `1..4`. Convert `RGB -> BGR` solely at the MaskTerial call boundary; keep RGB for metrics and plots.
4. **Windows Safety:** Never use Python `multiprocessing` (use `concurrent.futures.ThreadPoolExecutor` or sequential `tqdm`); always set `matplotlib.use("Agg")` and never call `plt.show()`.
5. **Repo Imports:** Always add repo root (`Path(__file__).resolve().parents[1]`) to `sys.path` in scripts under `scripts/`.
6. **Cross-Split Hygiene:** Always apply `exclude_for_cross_domain_eval` / `exclude_by_directed_pair` from `results/eda/duplicate_audit.json` during cross-domain benchmarking (`Real_GrapheneM` train has 100% overlap with `Real_GrapheneH`).
7. **Speck Filtering:** Filter `< 50 px` mask specks on `Real_GrapheneL` during instance evaluation (contains `1 px` fragments).
8. **U-Net Sampling:** Use flake-centered `512x512` crops (75% flake-jittered / 25% hard-negative bare substrate) + Dice + Focal/Weighted CE + AMP on RTX 3050 6GB.
9. **VRAM Awareness:** MaskTerial `AMM_head` peaks at `5,772.9 MB` allocated / `7,288.0 MB` reserved on RTX 3050 6GB (spilling slightly into Windows shared memory); run single-stream sequential inference (`torch.inference_mode()`) and free cache between model runs on Day 4.

## 5. Verified Day 2 Milestones (Jan 1)
- **Cross-Split Duplicate Audit (`scripts/02_audit_duplicates.py`, `results/eda/duplicate_audit.json`):**
  - Scanned `3,387` graphene images (`H/M/L`, train + test); **`0` within-split duplicates**.
  - Cross-split leakage caught: `H vs M = 611` exact MD5 duplicates (`325/325` M train overlap with H; `164 tr-tr`, `165 tr-te`, `161 te-tr`, `121 te-te`); `H vs L = 293` shared stems (`0` MD5, `292` perceptual matches); `M vs L = 322` shared stems (`0` MD5, `321` perceptual matches).
  - Unshared clean test tiles remaining: `198` (H), `42` (M), `1,082` (L).
- **Layer 0 (`src/adapters/`) & Layer 1 (`src/preflight/`):**
  - Implemented `ScanTile`, `ScanFolder`, `MicroscopeAdapter`, `ZenodoMaskTerialAdapter`, `fit_background_plane` (MAD-initialized 3-iter 2D quadratic + `2.0 sigma` clipping), `devignette_image`, signed `float32` `compute_optical_contrast`, and `OpticalPreflightGate`.
  - Verified on 50 flake-containing test tiles/split (`scripts/02_verify_layer0_layer1.py`, `results/eda/preflight_metrics.json`, `results/eda/preflight_before_after.png`):
    - Latency: `312.7–420.7 ms/tile` (mean; p95 `362.9–522.6 ms/tile`); Saturation pass `100.0%`; Focus pass `96.0%` (H), `84.0%` (M), `74.0%` (L), `100.0%` (hBN).
    - Negative Blue contrast on `Real_hBN_Thin` preserved: `-0.0443 ± 0.0523` (naive) -> `-0.0456 ± 0.0526` (Layer 1).
    - True MAD-inlier bare-substrate vignetting (excluding unlabeled bright bulk graphite/hBN flakes that carry `mask == 0` and caused the apparent `±5–8%` Day 1 ROI drop): H `+0.054% -> -0.034%`, M `+0.096% -> +0.011%`, L `-0.006% -> -0.158%`, hBN `+0.267% -> +0.099%` (63% mean reduction).
- **MaskTerial GPU Smoke Test (`scripts/03_smoke_maskterial.py`, `results/benchmarks/maskterial_smoke.json`, `results/benchmarks/maskterial_smoke_grid.png`):**
  - Stack: `SEG_M2F_GrapheneH` + `CLS_AMM_GrapheneH` + `PP_L2_material_agnostic` on RTX 3050 6GB (`torch 2.5.1+cu124`, CUDA).
  - Model load: `2.69 s`, `179.9 MB` allocated after load.
  - Note: `PP_L2_material_agnostic/model.joblib` emits a scikit-learn `1.5.1 -> 1.10.0` `InconsistentVersionWarning` but executes cleanly.
  - Timed inference (5 `Real_GrapheneH` 1L test tiles, `seed=42`, 1 untimed warmup):
    - Latency: **`1,090.7 ± 43.3 ms/tile`** (median `1,077.1`, range `1,053.0–1,172.6 ms`).
    - Peak VRAM: **`5,772.9 MB` allocated** (`< 6,000 MB`), `7,288.0 MB` reserved.
    - 1-Layer metrics: **mean IoU `0.754`, mean Dice `0.776`** (`pooled IoU 0.882`, `pooled Dice 0.937`; 4/5 tiles `IoU 0.889–0.975`, 1 missed faint flake `0.000`).
    - Total instances (`1L/2L/3L/4L`): GT `7/6/1/1` vs. Pred `6/4/1/5`.

## 6. Verified Day 3 Milestones (Jan 2)
- **Day 3A — Lightweight ResNet18 U-Net (`src/detectors/unet_detector.py`, `scripts/04_train_unet.py`):**
  - Stratified 85/15 split on `Real_GrapheneH/train` ONLY (`results/unet/train_val_split.json`): `372` train / `66` val (`0` overlap; `test` split untouched).
  - Flake-centered `512x512` crops (`640`/epoch, `75%` flake-jittered with `2x` `1L` oversampling / `25%` random & hard-negative bare substrate), `0.5 CE(w=[0.1,3,2,2,2]) + 0.5 Dice(1..4)`, `AdamW(lr=3e-4)`, `CosineAnnealingLR`, `30` epochs AMP (`num_workers=0`).
  - Best checkpoint (`weights/unet/best.pth`, `54.76 MB`, epoch `26/30`, full-tile `1200x1920` val):
    - **`1L`: IoU `0.5362`, Dice `0.6981`** | `2L`: IoU `0.3514`, Dice `0.5201` | `3L`: IoU `0.3072`, Dice `0.4701` | `4L`: IoU `0.2470`, Dice `0.3961`.
    - **Macro (`1L–4L`): IoU `0.3605`, Dice `0.5211`** | Selection score: `0.6096`.
    - Peak train VRAM: `1,870.1 MB` allocated (`2,476.0 MB` reserved) | Train time: `1,441.2 s` (`24.02 min`).
  - Outputs verified: `results/unet/train_metrics.json`, `results/unet/training_curves.png`, `results/unet/val_predictions_grid.png`.
- **Day 3B — ONNX Export, Parity & Latency Benchmark (`scripts/05_export_onnx.py`, `results/unet/onnx_benchmark.json`):**
  - Exported `weights/unet/unet_graphene.onnx` (`54.66 MB`, `opset 17`, dynamic `B/H/W`, `onnx.checker` passed in `3.45 s`).
  - Numerical parity (`5` `Real_GrapheneH/val` tiles):
    - PyTorch CPU FP32 vs ONNX CPU FP32: `max_diff=1.030e-04`, `mean_diff=1.017e-06`, **`100.00000%` pixel agreement**.
    - PyTorch GPU AMP FP16 vs ONNX CPU FP32: `max_diff=1.712e-01`, `mean_diff=1.556e-03`, **`99.99972%` pixel agreement**.
  - Full-tile (`1200x1920 -> 1216x1920`) latency & VRAM (`10` val tiles, `2` warmups; ORT `1.32.0`, `CPUExecutionProvider`, `cpu_count=16`, auto threads):
    - **U-Net GPU (AMP FP16):** **`244.0 ± 13.6 ms/tile`** (`median 238.0`, `p95 268.1`, `4.10 FPS`, **`4.47x` vs MaskTerial GPU**), Peak VRAM **`993.4 MB`** alloc (`1,476 MB` resv).
    - **U-Net GPU (FP32):** **`293.2 ± 24.5 ms/tile`** (`median 290.1`, `p95 330.2`, `3.41 FPS`, `3.72x`), Peak VRAM `960.5 MB` alloc (`1,508 MB` resv).
    - **U-Net ONNX CPU (FP32):** **`1,208.1 ± 13.4 ms/tile`** (`median 1,204.5`, `p95 1,229.2`, `0.83 FPS`, `0.90x` vs MaskTerial GPU, **`0.0 MB` VRAM**).

## 7. Verified Day 4 Milestones (Jan 3)
- **Day 4A — Unified `BaseDetector` Contract & 2DMatGMM Fit (`src/detectors/base.py`, `maskterial_detector.py`, `gmm_detector.py`, `scripts/06a_verify_detectors.py`):**
  - Unified `FlakeInstance`, `DetectionResult`, `BaseDetector` (`predict` + `close`), and `semantic_mask_to_instances(min_area_px=50)` across all 4 detectors (`2DMatGMM`, `MaskTerial`, `Unet-GPU-AMP`, `Unet-ONNX-CPU`).
  - Reused `third_party/2DMatGMM` Numba kernels (`get_mean_background_values_numba`, `calculate_contrast_image`, `_generate_mh_distance_map_from_contrast_image`) and L2 FP logistic regression; adapted supervised 5-class (`0=BG, 1..4=layers`) Gaussian fit strictly on `372` `Real_GrapheneH/train` tiles (`weights/gmm/gmm_graphene_h.json`).
  - Sequential val smoke check (`results/benchmarks/detectors_smoke_val.json`, 5 `1L` val tiles): all contract assertions passed, zero VRAM contention.
- **Day 4B — Full Leakage-Free Multi-Split Test Benchmark & `FIG-05` (`scripts/06_benchmark_detectors.py`, `results/benchmarks/detector_benchmarks.json`, `results/benchmarks/detector_pareto_plot.png`):**
  - Deterministic manifests saved to `results/benchmarks/eval_manifests.json` (`seed=42`, applying `duplicate_audit.json` directed exclusions):
    - `Real_GrapheneH_test_all`: `480` (`170` 1L / `228` 2–4L / `82` empty)
    - `Real_GrapheneH_test_onnx100`: `100` stratified (`35` / `48` / `17`)
    - `Real_GrapheneM_test_dedup`: `71` remaining (`286/357` excluded; `25` / `30` / `16`)
    - `Real_GrapheneL_test_dedup300`: `300` stratified from `1,111` clean pool (`251/1,362` excluded; `120` / `93` / `87`)
  - In-domain `Real_GrapheneH/test` results:
    - **`2DMatGMM` (CPU, n=480):** `1L IoU 0.3344`, `1L Dice 0.5012` (`P 0.343 / R 0.929`), `Macro F1 0.6091`, `241/1,498` GT/Pred 1L inst, `67.1%` empty FP, `823.1 ± 705.4 ms/tile`, `0.0 MB` VRAM.
    - **`Unet-GPU-AMP` (RTX 3050, n=480):** `1L IoU 0.4132`, `1L Dice 0.5848` (`P 0.447 / R 0.847`), `Macro F1 0.4678`, `241/935` GT/Pred 1L inst, `25.6%` empty FP, **`249.9 ± 19.9 ms/tile` (`4.17x` vs MaskTerial)**, **`993.4 MB` VRAM**.
    - **`Unet-ONNX-CPU` (CPU ORT, n=100 strat.):** `1L IoU 0.4371`, `1L Dice 0.6083` (`P 0.466 / R 0.877`), `Macro F1 0.4865`, `47/176` GT/Pred 1L inst, `23.5%` empty FP, `1,226.7 ± 52.4 ms/tile`, **`0.0 MB` VRAM**.
    - **`MaskTerial` (RTX 3050, n=480):** **`1L IoU 0.7762`, `1L Dice 0.8740`** (`P 0.890 / R 0.858`), **`Macro F1 0.7574`**, **`241/250` GT/Pred 1L inst**, **`3.7%` empty FP**, `1,041.1 ± 40.4 ms/tile`, `5,772.9 MB` VRAM.
  - Leakage-free cross-setup `1L` Dice (`H -> H` / `H -> M dedup n=71` / `H -> L dedup n=300`):
    - `2DMatGMM`: `0.5012` / `0.2600` (`75.0%` empty FP) / `0.4636` (`72.4%` empty FP)
    - `Unet-GPU-AMP`: `0.5848` / **`0.5955`** (`43.8%` empty FP) / **`0.5857`** (`19.5%` empty FP) — flat across all 3 setups!
    - `MaskTerial`: **`0.8740`** / **`0.8050`** (`12.5%` empty FP) / **`0.8619`** (`3.4%` empty FP)

## 8. Verified Day 5 Milestones (Jan 4)
- **Layer 2B — Sub-Flake Terrace & Cleanliness Decomposer (`src/terrace/decomposer.py`, `scripts/07_ablate_terrace.py`):**
  - Leakage-free `1L` signed-RGB contrast profile calibrated strictly on `372` `Real_GrapheneH/train` tiles (`weights/terrace/terrace_profile_graphene_h.json`): `step_L2 = 0.1366`, `mahalanobis_max = 2.5`, `split_std_thresh = 0.04` (selected on `Real_GrapheneH/val`, 66 tiles).
  - Exact `Real_GrapheneH/test` touching-1L subset matched Day 1 EDA identically: **`59` tiles (`75` touching GT `1L` instances `>= 50 px`)**; `union = 148` tiles with `Real_GrapheneH_test_onnx100`.
  - **Honest val-tuning note:** All grid points `(mh ∈ {2.5,3.0,3.5}, std ∈ {0.04,0.05})` triggered `recall_drop ≥ 5%` (`obj = -1.0`), so the grid fell through to the first entry (`mh=2.5, std=0.04`). This sharply improved precision, bleed, and cleanliness with a transparent recall tradeoff:
    - **`Unet-GPU-AMP` (+`139.9 ms/tile` L2B, Touching 59):** `1L IoU 0.4575 -> 0.5632 (+0.106)`, `1L Dice 0.6278 -> 0.7206 (+9.3 pts)`, `P 0.530 -> 0.842`, `R 0.769 -> 0.630`, **`bleed 15.12% -> 3.13% (-79.3%)`**, **`merge contam 31.4% -> 12.3% (-60.8%)`**, `cleanliness 0.426 -> 0.490` (`76` splits / `118` rej / `756` specks).
    - **`Unet-GPU-AMP` (Strat-100):** `1L IoU 0.4373 -> 0.5827 (+0.145)`, **`1L Dice 0.6085 -> 0.7363 (+12.8 pts)`**, **`bleed 17.58% -> 1.42% (-91.9%)`**, **`empty FP 23.5% -> 11.8% (-50%)`**, `clean 1L area 2,116 -> 2,321 px`.
    - **`MaskTerial` (+`69.2 ms/tile` L2B, Touching 59):** `1L IoU 0.6517 -> 0.6282`, `1L Dice 0.7891 -> 0.7716`, `P 0.892 -> 0.910`, `R 0.707 -> 0.670`, **`bleed 1.96% -> 0.76% (-61.2%)`**, **`merge contam 8.6% -> 4.7% (-45.3%)`**, `cleanliness 0.490 -> 0.529` (`22` splits / `3` rej / `28` specks).
    - **`MaskTerial` (Strat-100):** `1L IoU 0.7725 -> 0.7285`, `1L Dice 0.8717 -> 0.8429`, `P 0.854 -> 0.902`, `R 0.890 -> 0.792`, **`bleed 2.50% -> 0.04% (-98.4%)`**, `cleanliness 0.497 -> 0.565`, `empty FP 5.9% -> 5.9%`.
  - Saved `results/benchmarks/terrace_ablation.json` and `results/benchmarks/terrace_ablation.png` (`FIG-06`, visually verified: surgical 1L/2L terrace splits on `MaskTerial` rows 3–4, `bleed 27.6% -> 0.4%` and `16.1% -> 0.5%`).

## 9. Verified Day 6 Milestones (Jan 5)
- **Scale Metadata Audit:** None of the `meta_data/*.json` files in Zenodo 15765514 record physical `pixel_size_um` or objective magnification; Layer 3A explicitly uses `resolve_pixel_size` with documented nominal fallback `0.25 um/px` (`pixel_size_source="nominal_0.25um_px"`).
- **Layer 3A — Inscribed Device Geometry, Clearances & Overlap Stitcher (`src/metrology/geometry.py`, `src/metrology/stitcher.py`, `scripts/08_verify_metrology.py`):**
  - Exact L2 distance-transform `compute_max_inscribed_circle` (Corbino disk) + Numba monotonic-stack rotated `compute_max_inscribed_rectangle` (`0..170 deg`, step `10 deg`, strict containment check) + Layer 1 bulk-obstacle detection + Euclidean bulk & terrace clearances + transparent `0..100` `usability_score`.
  - **Part A — OverlapTileStitcher 2x2 Synthetic Stress Test (15% overlap, 3 large real 1L tiles):** **`3/3 PASS`** — `raw=4 -> dedup=1` (zero double-counting), `crossed_seam=True`, **`0.00%` error** across area, inscribed beam area, and Corbino diameter (`max_shift=0.00 px` via `cv2.phaseCorrelate`).
  - **Part B — Table C Inscribed Device Metrology (`Real_GrapheneH/test`, `59` Touching-1L tiles, nominal `0.25 um/px`):**
    - `MaskTerial` OFF -> ON: `80 -> 74` total 1L, `50 -> 47` usable 1L, **GT purity `84.0% -> 89.4%`**, mean usable beam **`49.74 -> 50.87 um^2`**, mean Corbino D **`6.24 -> 6.28 um`**, usability `77.2 -> 78.3`.
    - `Unet-GPU-AMP` OFF -> ON: `244 -> 123` total 1L, `83 -> 41` usable 1L, **GT purity `39.8% -> 78.0%` (`+38.2 pts`)**, mean usable beam **`54.53 -> 65.56 um^2` (`+20.2%`)**, mean Corbino D `4.23 -> 4.14 um`.
  - Top real `1L` candidate (`MaskTerial + Layer 2B`): `7ffd8358-d` (`194.2 um^2`, beam `18.8x4.8 um`, Corbino `D=9.5 um`, bulk clr `219.5 um`, cleanliness `0.680`, usability `90.4`, `PASS`).
  - Saved `results/metrology/layer3a_metrics.json` and `results/metrology/layer3a_geometry_overlays.png` (2x3 visual proof grid, 150 DPI).

## 10. Verified Day 7 Milestones (Jan 6)
- **Layer 3B — Marker-Free Bulk-Landmark Constellations & 3-Zoom Cleanroom Finder Cards (`src/metrology/constellation.py`, `scripts/09_generate_finder_cards.py`):**
  - Implemented `BulkLandmark`, `ConstellationSignature`, `extract_constellation`, proper 2D rigid Kabsch/Procrustes `relocalize_target_from_constellation` (`det(R) = +1`), and `render_finder_card` (150 DPI 3-zoom card with calibrated micron scale bars & bottom metrology spec strip).
  - **Synthetic Stage-Rotation Relocalization Stress Test (`18` trials across `6` `K>=2` Top-10 flakes, `±180°` rot, `±500 px` trans, `σ=0.5 px` jitter, `3` distractors):**
    - **`K=3` triangles (`12` trials): `12/12` (`100.0%`) `<2.0 px` success!** Mean error **`0.332 px` (`0.083 um`)**, max error **`0.913 px` (`0.228 um`)**, mean angle error **`0.052°`** (max `0.141°`).
    - **`K=2` pairs (`6` trials): `1/6` (`16.7%`)** — proves `K>=3` non-collinear landmarks are strictly required for unambiguous marker-free relocalization (`4/5` failures are exact `178–180°` swap ambiguities with identical pairwise distance; `1` jitter-amplified short baseline `3.27 px`).
    - Overall `K>=2`: `13/18` (`72.2%`).
  - Rendered Top-5 Finder Cards (`card_rank01_7ffd8358.png` .. `card_rank05_7ffd8358.png`) + **Hero `FIG-07` (`results/finder_cards/hero_finder_card.png`)**: Rank #3 (`167ba62c-356`, `3` landmarks, `12.75x6.75 um` beam, `D=9.50 um` Corbino, `clr=13.3 um`, usability `90.0`, `SPEC PASS`, `nominal_0.25um_px`).
  - Saved `results/finder_cards/constellation_metrics.json`.

## 11. Verified Day 8 Milestones (Jan 7)
- **Layer 4A — Statistical Yield Analytics & Process Optimization (`src/analytics/yield_analyzer.py`, `scripts/10_run_yield_and_queue.py`):**
  - Implemented `BatchYieldSummary`, `RecipeComparisonResult`, vectorized exact `cliffs_delta`, and `YieldAnalyzer` (1,000-resample bootstrap 95% CIs `seed=42`, `scipy.stats.kruskal`, pairwise `scipy.stats.mannwhitneyu`, `scipy.stats.spearmanr`, CSV/JSON export with explicit `pixel_size_source="nominal_0.25um_px"`).
  - **Real Cross-Setup GT Yield (leakage-free `eval_manifests.json`, `min_area_px=50`, nominal `0.25 um/px`):**
    - `Real_GrapheneH` (`n=480`): `241` total `1L`, `162` usable `1L`, `50.2/100`, **`33.8 [27.7, 40.2]` usable/100**, med area `77.69 um^2`, mean beam `70.13 um^2`, touching `28.6%`, `K>=3` `83.0%`.
    - `Real_GrapheneM_dedup` (`n=71`): `32` total `1L`, `16` usable `1L`, `45.1/100`, **`22.5 [11.3, 33.8]` usable/100**, med area `43.91 um^2`, mean beam `49.10 um^2`, touching `18.8%`, `K>=3` `96.9%`.
    - `Real_GrapheneL_dedup300` (`n=300`): `222` total `1L`, `118` usable `1L`, `74.0/100`, **`39.3 [29.7, 48.0]` usable/100**, med area `47.53 um^2`, mean beam `48.51 um^2`, touching `27.0%`, `K>=3` `97.7%`.
    - Kruskal-Wallis: `H = 1.676, p = 0.4325` (no statistically significant difference in *usable* monolayer yield per 100 tiles across setups despite `L` having more smaller `1L` flakes; pairwise `|Cliff's delta| <= 0.073`).
  - **Synthetic Recipe Demo (SEPARATE unit test, strictly isolated from real Zenodo stats):** `passed=True` (`KW H = 32.30, p = 4.533e-07`, recovered `R4_140C_3mms`, Spearman `bake_temp_C rho = +0.313`, `peel_speed_mm_s rho = -0.313`, both `p = 1.03e-08`).
- **Layer 4B — Active Raman/AFM Verification Queue (`src/analytics/active_queue.py`, `scripts/10_run_yield_and_queue.py`):**
  - Strictly enforces `relocalization_ready = (k_landmarks >= 3)` (per Day 7 `K=3` vs `K=2` relocalization proof).
  - Strictly sequential GPU run on `Real_GrapheneH_test_onnx100` (`100` strat. tiles): `MaskTerial + L2B + L3A/3B` (`46` candidates across `30` tiles, `Peak VRAM = 5,772.9 MB` / closed cleanly) -> `Unet-GPU-AMP + L2B` (`Peak VRAM = 1,001.4 MB`).
  - Pool: `24/46` confirmed usable (`52.2%`), `10/46` model errors (`21.7%`; oracle: `gt_1L_purity >= 0.50` usable, `< 0.50` or `gt_bleed_ratio >= 0.15` error).
  - **Exploitation (Usability):** **`5/5 (100%)` @ B=5, `10/10 (100%)` @ B=10, `15/15 (100%)` @ B=15**, `18/20 (90%)` @ B=20, `22/25 (88%)` @ B=25.
  - **Hybrid Active (60/40):** `8/10 (80.0%, +42.7 min saved)`, `12/15 (80.0%, +64.0 min saved)`, **`17/20 (85.0%, +100.7 min saved)`** vs. Random `10.54 ± 1.75`! Immediately caught Rank #10 `8e2d9357-cea #3` (`gt_1L_purity = 0.00`, `mh = 2.02`, `disagr = 1.00`).
  - **Honest error-discovery finding:** `Unet-GPU-AMP` FNs cause `detector_disagreement = 1.00` on several valid `MaskTerial` `1L` flakes (Ranks #3–#7, `gt_1L_purity = 0.89–0.97`, `mh = 0.75–1.19`), so raw 50/50 `disagreement + Mahalanobis` lagged Random on error catching (`1` vs `1.92–4.28` at `B=10–20`), whereas `mahalanobis_1L_dist` alone cleanly separated the FP (`2.02` vs `0.75–1.21`).
  - Saved `results/analytics/layer4_metrics.json`, `results/analytics/flake_catalog_h100.csv`, `results/analytics/raman_verification_queue.csv` (Top-15 hybrid queue), and `results/analytics/yield_and_active_queue.png` (`FIG-08`, visually verified, zero overlap).

## 12. Verified Day 9 Milestones (Jan 8)
- **Zero-Code Cross-Setup Ablations & `Real_hBN_Thin` Transfer (`scripts/11_ablate_domain_and_hbn.py`, zero `src/` edits):**
  - **Part A — Layer 1 Flat-Field Chromatic Normalization Ablation (`OFF` vs. `ON`, Table B):**
    - Leakage-free `ref_bg_rgb = [114.51, 105.30, 163.24]` computed strictly across the `372` `Real_GrapheneH/train` tiles (`~326–339 ms/tile` Layer 1 overhead).
    - **`MaskTerial` (`H -> M dedup, n=71`):** `1L IoU 0.6736 -> 0.6887 (+0.0151)`, `1L Dice 0.8050 -> 0.8157 (+0.0107)`, `Macro F1 0.7594 -> 0.7731 (+0.0137)`, **`Empty FP 12.5% -> 6.2% (-6.2 pp)`**.
    - **`MaskTerial` (`H -> L dedup300, n=300`):** `1L IoU 0.7573 -> 0.7660 (+0.0087)`, `1L Dice 0.8619 -> 0.8675 (+0.0056)`, `Macro F1 0.7196 -> 0.7260 (+0.0065)`, **`Empty FP 3.4% -> 2.3% (-1.1 pp)`**.
    - **`Unet-GPU-AMP` (`H -> M dedup, n=71`):** `1L IoU 0.4239 -> 0.4186 (-0.0053)`, `1L Dice 0.5955 -> 0.5902 (-0.0053)`, `Macro F1 0.5327 -> 0.5538 (+0.0211)`, `Empty FP 43.8% -> 50.0% (+6.2 pp)`.
    - **`Unet-GPU-AMP` (`H -> L dedup300, n=300`):** **`1L IoU 0.4141 -> 0.5894 (+0.1753)`**, **`1L Dice 0.5857 -> 0.7417 (+0.1560)`**, **`Macro F1 0.4087 -> 0.5945 (+0.1858)`**, `Empty FP 19.5% -> 21.8% (+2.3 pp)`.
  - **Part B — Layer 2B `mahalanobis_max` Operating-Point Sweep (`MaskTerial`, `59` Touching-1L tiles, `75` GT instances):**
    - `OFF (raw)`: `1L IoU 0.6517`, `Dice 0.7891`, `P 0.892 / R 0.707`, `Bleed 1.96%`, `Merge Contam 8.6%`.
    - `mahalanobis_max in [2.5, 3.5, 4.5, 6.0]`: identical `1L IoU 0.6282`, `Dice 0.7716`, `P 0.910 / R 0.670`, `Bleed 0.76%`, `Merge Contam 4.7%`, `22` splits / `3` rejected / `28` specks.
    - `inf (Stage C only, min_rg_contrast=-1e9)`: `1L IoU 0.6283`, `Dice 0.7717`, `P 0.910 / R 0.670`, **`Bleed 0.75% (-61.7%)`**, **`Merge Contam 4.5% (-47.7%)`**, `22` splits / `0` rejected / `28` specks. Cleanly proves ~100% of the `3.7 pp` recall drop comes from Stage C (bimodal split + opening trim), not Stage B rejection.
  - **Part C — Zero-Code `Real_hBN_Thin` Transfer (full `62`-tile test split, classes `0..3`):**
    - **Signed Blue Contrast Audit (`C_B = (bg_B - img_B) / max(bg_B, 1.0)`):** `1L` `med = -0.0353` (`89.3%` neg, `min = -0.6460`), `2L` `med = -0.2374` (`99.5%` neg), `3L` `med = -0.4284` (`99.8%` neg) — zero `uint8` underflow.
    - **`MaskTerial-hBN` (`M2F + CLS_AMM_hBN_Thin [GMM head] + PP_L2`):** `1L IoU 0.3332`, `1L Dice 0.4999` (`P 0.364 / R 0.800`), `2L Dice 0.7860`, `3L Dice 0.6225`, **`Macro F1 (1–3L) 0.6362`**, **`Bin >=1L Dice 0.6105`**, `Empty FP 71.4%`, `1,081.8 ms/tile`, `5,772.9 MB` VRAM (`0` unexpected labels).
    - **`2DMatGMM-hBN` (4-class fit on `73` train tiles, `weights/gmm/gmm_hbn_thin.json`, no FP LR):** `1L IoU 0.0063`, `1L Dice 0.0125` (`P 0.006 / R 0.776`), `Macro F1 0.2648`, `Empty FP 100.0%`, `5,166.6 ms/tile`, `0.0 MB` VRAM.
    - **Layer 3A thin-hBN metrology (nominal `0.25 um/px`):** `108` detected `class 1`, `86` usable (`79.6%`), mean beam `32.7 um^2`, mean Corbino `D = 5.15 um`, mean bulk clr `28.9 um`.
  - Saved `results/benchmarks/day9_ablations_hbn.json`, `weights/gmm/gmm_hbn_thin.json`, `results/benchmarks/cache_day9/*`, and `results/benchmarks/domain_shift_and_hbn.png` (`FIG-09`, visually verified, zero overlap).

## 13. Verified Day 10 Milestones (Jan 9)
- **Installed packages in `.venv`:** `streamlit 1.69.0`, `pytest 9.2.0` (verified clean alongside existing `torch`/`cv2`/`numpy`/`scipy`).
- **Layer 5 — Static Offline HTML Cleanroom Chip Report (`src/reporting/html_report.py`, `src/reporting/__init__.py`):**
  - `generate_chip_report_html(...)`: self-contained UTF-8 HTML5, inline CSS, zero external CDNs, base64-embedded PNG Finder Cards, 4 sections (Executive KPI Strip, Ranked Candidate & Raman/AFM Queue Table, Top Finder Cards Gallery, Provenance Footer).
- **Unified End-to-End CLI (`scripts/run_pipeline.py`):**
  - Supports `--input-dir`, `--max-tiles`, `--tile-stems`, `--detector {unet_onnx,unet_gpu,maskterial,gmm}`, `--material {graphene,hbn}`, `--pixel-size-um`, `--layer1-norm/--no-layer1-norm`, `--layer2b/--no-layer2b`, `--top-k-cards`, `--out-dir`, and `DeviceSpec` flags.
  - **Smoke Test 1 (GPU `maskterial`, 5 curated `Real_GrapheneH` stems -> `results/pipeline_demo/`):** `24.2 s` | `1L = 7 (usable = 7, K>=3 = 3)` | `5` base64 Finder Cards | `peak_vram = 5,772.9 MB` | `chip_report.html` generated with `0` external CDNs.
  - **Smoke Test 2 (CPU `unet_onnx`, `--max-tiles 2` -> `results/pipeline_demo_cpu/`):** `7.9 s` | `1L = 2 (usable = 2, K>=3 = 2)` | `2` base64 Finder Cards | **`peak_vram = 0.0 MB`** | `chip_report.html` generated with `0` external CDNs.
- **Interactive Streamlit Demo (`app.py`):**
  - Sample tile selector + PNG/JPG upload, detector switcher (`U-Net ONNX (CPU)` default, `U-Net GPU (AMP)`, `MaskTerial (GPU)`) with strict single-GPU VRAM safety (`prev.close()` + `gc.collect()` + `torch.cuda.empty_cache()`), Layer 1/2B toggles, `DeviceSpec` sliders, 3 tabs (Detection & Geometry Overlay, 3-Zoom Finder Card with PNG download, Layer 1 Signed Contrast Diagnostics). Passed `py_compile` and headless import check.
- **Automated CPU-Only Pytest Suite (`tests/test_pipeline_core.py`):**
  - Zero dependency on `data/raw/` or `weights/`; **`6 passed in 6.82s`** (signed negative hBN Blue contrast + float64 Laplacian, exact inscribed circle/rotated rect `<2%`, overlap stitcher `raw=4->dedup=1`, `K=3` rigid relocalization `<2 px` & `det(R)=+1`, `YieldAnalyzer` + `ActiveVerificationQueue`, offline HTML report).

## 14. Locked 6-Layer Architecture & Day 1–11 Roadmap
- [x] **Day 1 (Dec 31):** Native Windows GPU env + Zenodo data/weights + `scripts/01_inspect_data.py` EDA.
- [x] **Day 2 (Jan 1):** `scripts/02_audit_duplicates.py` + **Layer 0** (`src/adapters/`) + **Layer 1** (`src/preflight/`) + MaskTerial GPU smoke test (`scripts/03_smoke_maskterial.py`). *(Note: private GitHub repo push tracked separately.)*
- [x] **Day 3 (Jan 2):** **Layer 2A** PyTorch U-Net training (`scripts/04_train_unet.py`) + ONNX CPU export & latency benchmark (`scripts/05_export_onnx.py`).
- [x] **Day 4 (Jan 3):** **Layer 2A** Unified `BaseDetector` wrapping MaskTerial GPU, 2DMatGMM, and U-Net GPU/ONNX + full leakage-free H/M/L & cross-setup benchmarks (`scripts/06a_verify_detectors.py`, `scripts/06_benchmark_detectors.py`, `FIG-05`).
- [x] **Day 5 (Jan 4):** **Layer 2B** Sub-Flake Terrace & Cleanliness Decomposer (`src/terrace/`) + touching-terrace ablation (`scripts/07_ablate_terrace.py`, `FIG-06`).
- [x] **Day 6 (Jan 5):** **Layer 3A** Overlap-aware tile stitcher + inscribed clean rectangles (beams) & circles (Corbino disks) + bulk-graphite clearance (`src/metrology/`, `scripts/08_verify_metrology.py`).
- [x] **Day 7 (Jan 6):** **Layer 3B** Marker-Free 3-Zoom Constellation Finder Cards (`src/metrology/constellation.py`, `scripts/09_generate_finder_cards.py`, `FIG-07`).
- [x] **Day 8 (Jan 7):** **Layer 4** Raman/AFM Active Verification Queue + Bootstrap Yield Analytics (`src/analytics/`, `scripts/10_run_yield_and_queue.py`, `FIG-08`).
- [x] **Day 9 (Jan 8):** Freeze all ablations (Layer 1 ON/OFF, Layer 2B sweep) + zero-code `Real_hBN_Thin` transfer + publication figures (`scripts/11_ablate_domain_and_hbn.py`, `FIG-09`).
- [x] **Day 10 (Jan 9):** **Layer 5** Static HTML Chip Report (`src/reporting/`) + Streamlit demo (`app.py`) + end-to-end CLI (`scripts/run_pipeline.py`) + CPU-only pytest suite (`tests/test_pipeline_core.py`).
- [ ] **Day 11 (Jan 10):** Final polish, README with benchmark tables & hero figures, flip GitHub Private -> Public, update Aalto 4104 Motivation Letter (1 sentence + repo link).
