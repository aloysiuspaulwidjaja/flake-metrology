"""Standalone EDA and integrity inspection script for Real Graphene (H/M/L) and Real hBN Thin splits.

Outputs:
    - Terminal ASCII summary tables
    - results/eda/dataset_summary.json
    - results/eda/graphene_hml_comparison.png (150 DPI)
    - results/eda/adjacent_terraces_examples.png (150 DPI)
"""

from __future__ import annotations

import json
import math
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from pycocotools import mask as mask_utils
from tqdm import tqdm

# Reproducibility
SEED = 42
np.random.seed(SEED)
random.seed(SEED)

# Paths
REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "results" / "eda"

SPLITS: list[tuple[str, Path]] = [
    ("Real_GrapheneH", REPO_ROOT / "data" / "raw" / "graphene" / "Real_GrapheneH"),
    ("Real_GrapheneM", REPO_ROOT / "data" / "raw" / "graphene" / "Real_GrapheneM"),
    ("Real_GrapheneL", REPO_ROOT / "data" / "raw" / "graphene" / "Real_GrapheneL"),
    ("Real_hBN_Thin", REPO_ROOT / "data" / "raw" / "hbn" / "Real_hBN_Thin"),
]

GRAPHENE_SPLITS = ["Real_GrapheneH", "Real_GrapheneM", "Real_GrapheneL"]
SUBSETS = ["train", "test"]
MAX_WORKERS = 8
BASELINE_SAMPLE_SIZE = 100
ADJACENCY_RADIUS_PX = 5
ADJACENCY_MIN_AREA_PX = 100

# High-contrast RGB color palette for semantic class masks
CLASS_COLORS_RGB: dict[int, tuple[int, int, int]] = {
    0: (24, 28, 36),       # Background (dark slate for standalone GT mask plots)
    1: (0, 229, 255),      # 1-Layer: cyan
    2: (255, 214, 0),      # 2-Layer: yellow
    3: (255, 109, 0),      # 3-Layer: orange
    4: (255, 23, 68),      # 4-Layer: red-pink
}
DEFAULT_EXTRA_COLOR = (186, 104, 200)


# ---------------------------------------------------------------------------
# Low-level I/O & serialization helpers
# ---------------------------------------------------------------------------

def load_image_rgb_float32(path: Path) -> np.ndarray:
    """Load an image in BGR with OpenCV, convert to RGB, and cast to float32."""
    img_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise IOError(f"Failed to read image: {path}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return img_rgb.astype(np.float32)


def load_image_meta(path: Path) -> tuple[tuple[int, int], int, str]:
    """Read image to capture exact (H, W), channel count, and raw dtype string."""
    img_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise IOError(f"Failed to read image: {path}")
    h, w = img_bgr.shape[:2]
    ch = 1 if img_bgr.ndim == 2 else int(img_bgr.shape[2])
    return (int(h), int(w)), ch, str(img_bgr.dtype)


def load_mask_unchanged(path: Path) -> np.ndarray:
    """Load semantic mask unchanged and assert single-channel integer array."""
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise IOError(f"Failed to read mask: {path}")
    if mask.ndim != 2:
        raise ValueError(f"Mask is not single-channel (shape={mask.shape}): {path}")
    if not np.issubdtype(mask.dtype, np.integer):
        raise ValueError(f"Mask dtype is not integer (dtype={mask.dtype}): {path}")
    return mask


def to_native(obj: Any) -> Any:
    """Recursively convert NumPy/Path types to native JSON-safe Python objects."""
    if isinstance(obj, dict):
        return {str(k): to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_native(v) for v in obj]
    if isinstance(obj, set):
        return sorted(to_native(v) for v in obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, np.ndarray):
        return to_native(obj.tolist())
    return obj


def summarize_distribution(values: list[float] | np.ndarray) -> dict[str, Any]:
    """Compute count, mean, std, median, q25, q75, iqr, min, max for numeric array."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "median": None,
            "q25": None,
            "q75": None,
            "iqr": None,
            "min": None,
            "max": None,
        }
    q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "median": float(med),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def index_files_by_stem(directory: Path) -> tuple[dict[str, Path], list[str]]:
    """Map regular files in a directory by Path.stem and detect duplicate stems."""
    mapping: dict[str, Path] = {}
    duplicates: list[str] = []
    for p in sorted(directory.iterdir()):
        if not p.is_file():
            continue
        stem = p.stem
        if stem in mapping:
            duplicates.append(stem)
        else:
            mapping[stem] = p
    return mapping, sorted(set(duplicates))


# ---------------------------------------------------------------------------
# Section 1: Integrity, Schema, Class Distribution & Instance Sizes
# ---------------------------------------------------------------------------

def _process_pair_stats(
    args: tuple[str, Path, Path]
) -> dict[str, Any]:
    stem, img_path, mask_path = args
    img_hw, img_ch, img_dtype = load_image_meta(img_path)
    mask = load_mask_unchanged(mask_path)
    mask_hw = (int(mask.shape[0]), int(mask.shape[1]))
    hw_match = img_hw == mask_hw

    counts = np.bincount(mask.ravel())
    max_id = int(counts.size - 1)
    is_empty = bool(max_id == 0 or counts[1:].sum() == 0)
    unique_ids = [int(i) for i in np.nonzero(counts)[0]]
    total_flake_px = int(counts[1:].sum()) if counts.size > 1 else 0

    class_areas: dict[int, list[int]] = {}
    for cls_id in unique_ids:
        if cls_id == 0:
            continue
        binary = (mask == cls_id).astype(np.uint8)
        num_labels, labels = cv2.connectedComponents(binary, connectivity=8)
        if num_labels > 1:
            areas = np.bincount(labels.ravel())[1:]
            class_areas[cls_id] = [int(a) for a in areas]

    return {
        "stem": stem,
        "img_ext": img_path.suffix.lower(),
        "mask_ext": mask_path.suffix.lower(),
        "img_hw": img_hw,
        "img_channels": img_ch,
        "img_dtype": img_dtype,
        "mask_hw": mask_hw,
        "mask_dtype": str(mask.dtype),
        "hw_match": hw_match,
        "pixel_counts": counts,
        "is_empty": is_empty,
        "total_flake_px": total_flake_px,
        "class_areas": class_areas,
    }


def inspect_split_subset(
    split_name: str,
    split_dir: Path,
    subset: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Inspect one subset (train or test) of a split."""
    img_dir = split_dir / f"{subset}_images"
    mask_dir = split_dir / f"{subset}_semantic_masks"

    img_map, dup_imgs = index_files_by_stem(img_dir)
    mask_map, dup_masks = index_files_by_stem(mask_dir)

    img_stems = set(img_map.keys())
    mask_stems = set(mask_map.keys())
    matched_stems = sorted(img_stems & mask_stems)
    unmatched_imgs = sorted(img_stems - mask_stems)
    unmatched_masks = sorted(mask_stems - img_stems)

    tasks = [(s, img_map[s], mask_map[s]) for s in matched_stems]
    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for res in tqdm(
            ex.map(_process_pair_stats, tasks),
            total=len(tasks),
            desc=f"{split_name}/{subset}",
            leave=False,
        ):
            records.append(res)

    img_exts: set[str] = set()
    mask_exts: set[str] = set()
    resolutions: set[tuple[int, int]] = set()
    channels: set[int] = set()
    img_dtypes: set[str] = set()
    mask_dtypes: set[str] = set()
    shape_mismatches: list[str] = []

    pixel_counts_total: dict[int, int] = {}
    areas_by_class: dict[int, list[int]] = {}
    empty_count = 0
    flake_count = 0
    flake_records: list[dict[str, Any]] = []

    for r in records:
        img_exts.add(r["img_ext"])
        mask_exts.add(r["mask_ext"])
        resolutions.add(r["img_hw"])
        channels.add(r["img_channels"])
        img_dtypes.add(r["img_dtype"])
        mask_dtypes.add(r["mask_dtype"])
        if not r["hw_match"]:
            shape_mismatches.append(r["stem"])

        pc: np.ndarray = r["pixel_counts"]
        for cls_id, cnt in enumerate(pc.tolist()):
            if cnt > 0:
                pixel_counts_total[cls_id] = pixel_counts_total.get(cls_id, 0) + int(cnt)

        if r["is_empty"]:
            empty_count += 1
        else:
            flake_count += 1
            flake_records.append(
                {
                    "stem": r["stem"],
                    "img_path": img_map[r["stem"]],
                    "mask_path": mask_map[r["stem"]],
                    "total_flake_px": r["total_flake_px"],
                    "present_classes": sorted(r["class_areas"].keys()),
                }
            )

        for cls_id, areas in r["class_areas"].items():
            areas_by_class.setdefault(cls_id, []).extend(areas)

    total_pixels = int(sum(pixel_counts_total.values()))
    unique_ids = sorted(pixel_counts_total.keys())

    pixel_dist: dict[str, dict[str, Any]] = {}
    for cls_id in unique_ids:
        cnt = pixel_counts_total[cls_id]
        pct = (100.0 * cnt / total_pixels) if total_pixels > 0 else 0.0
        pixel_dist[str(cls_id)] = {
            "pixel_count": int(cnt),
            "pct_of_total": float(pct),
        }

    instance_stats: dict[str, dict[str, Any]] = {}
    for cls_id in sorted(areas_by_class.keys()):
        dist = summarize_distribution(areas_by_class[cls_id])
        instance_stats[str(cls_id)] = {
            "instance_count": int(dist["count"]),
            "area_median_px": dist["median"],
            "area_q25_px": dist["q25"],
            "area_q75_px": dist["q75"],
            "area_iqr_px": dist["iqr"],
            "area_min_px": dist["min"],
            "area_max_px": dist["max"],
        }

    summary = {
        "image_files": len(img_map),
        "mask_files": len(mask_map),
        "matched_pairs": len(matched_stems),
        "unmatched_image_stems": unmatched_imgs,
        "unmatched_mask_stems": unmatched_masks,
        "duplicate_image_stems": dup_imgs,
        "duplicate_mask_stems": dup_masks,
        "one_to_one_match": (
            len(unmatched_imgs) == 0
            and len(unmatched_masks) == 0
            and len(dup_imgs) == 0
            and len(dup_masks) == 0
        ),
        "image_extensions": sorted(img_exts),
        "mask_extensions": sorted(mask_exts),
        "resolutions_hw": [list(hw) for hw in sorted(resolutions)],
        "resolutions_vary": len(resolutions) > 1,
        "image_channels": sorted(channels),
        "image_dtypes": sorted(img_dtypes),
        "mask_dtypes": sorted(mask_dtypes),
        "mask_shape_mismatches": shape_mismatches,
        "unique_mask_pixel_ids": unique_ids,
        "empty_images": int(empty_count),
        "empty_pct": float(100.0 * empty_count / len(records)) if records else 0.0,
        "flake_containing_images": int(flake_count),
        "flake_containing_pct": float(100.0 * flake_count / len(records)) if records else 0.0,
        "total_pixels": total_pixels,
        "pixel_distribution": pixel_dist,
        "instance_stats": instance_stats,
    }
    return summary, flake_records


def _select_coco_with_class_file(rle_dir: Path) -> tuple[Path, list[Path]]:
    """Search recursively for *with_class*.json and pick the best top-level 300px file."""
    all_matches = sorted(rle_dir.rglob("*with_class*.json"))
    if not all_matches:
        raise FileNotFoundError(f"No *with_class*.json found under {rle_dir}")

    top_level = [p for p in all_matches if p.parent == rle_dir]
    preferences = [
        lambda p: p.name == "test_annotations_with_class_300.json",
        lambda p: p.name == "train_annotations_with_class_300.json",
        lambda p: "test" in p.name and "300" in p.name,
        lambda p: "300" in p.name,
        lambda p: "test" in p.name,
    ]
    for pred in preferences:
        for p in top_level:
            if pred(p):
                return p, all_matches
    if top_level:
        return top_level[0], all_matches
    return all_matches[0], all_matches


def _decode_rle_segmentation(seg: Any, height: int, width: int) -> np.ndarray:
    """Decode COCO RLE (compressed or uncompressed) segmentation to a boolean mask."""
    if isinstance(seg, dict):
        if isinstance(seg.get("counts"), list):
            rle = mask_utils.frPyObjects(seg, height, width)
        else:
            rle = seg
        return mask_utils.decode(rle).astype(bool)
    raise ValueError(f"Unsupported segmentation format: {type(seg).__name__}")


def verify_coco_rle_mapping(split_name: str, split_dir: Path) -> dict[str, Any]:
    """Load one COCO *with_class*.json file and cross-check decoded RLE vs semantic PNG masks."""
    rle_dir = split_dir / "RLE_annotations"
    coco_path, all_matches = _select_coco_with_class_file(rle_dir)
    data = json.loads(coco_path.read_text(encoding="utf-8"))

    categories = sorted(data.get("categories", []), key=lambda c: int(c["id"]))
    cat_map = {int(c["id"]): str(c["name"]) for c in categories}
    expected_cat_ids = set(cat_map.keys())

    subset = "test" if "test" in coco_path.name.lower() else "train"
    mask_dir = split_dir / f"{subset}_semantic_masks"
    mask_map, _ = index_files_by_stem(mask_dir)

    id_to_img = {int(im["id"]): im for im in data.get("images", [])}
    anns_by_img: dict[int, list[dict[str, Any]]] = {}
    for ann in data.get("annotations", []):
        anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)

    # Greedily pick smallest set of annotated images covering all category IDs
    candidates = []
    for img_id, anns in anns_by_img.items():
        if img_id not in id_to_img:
            continue
        stem = Path(id_to_img[img_id]["file_name"]).stem
        if stem not in mask_map:
            continue
        cats_present = {int(a["category_id"]) for a in anns}
        candidates.append((img_id, stem, cats_present, len(anns)))

    # Prefer the single image with maximum category coverage, then most annotations
    candidates.sort(key=lambda x: (-len(x[2]), -x[3], x[1]))
    chosen_ids: list[int] = []
    covered: set[int] = set()
    for img_id, _stem, cats_present, _n in candidates:
        if not chosen_ids or (cats_present - covered):
            chosen_ids.append(img_id)
            covered |= cats_present
        if expected_cat_ids.issubset(covered):
            break

    checked_images: list[dict[str, Any]] = []
    per_cat_total_px: dict[int, int] = {cid: 0 for cid in sorted(expected_cat_ids)}
    per_cat_match_px: dict[int, int] = {cid: 0 for cid in sorted(expected_cat_ids)}
    observed_mapping: dict[int, dict[int, int]] = {cid: {} for cid in sorted(expected_cat_ids)}

    for img_id in chosen_ids:
        im_info = id_to_img[img_id]
        stem = Path(im_info["file_name"]).stem
        sem_mask = load_mask_unchanged(mask_map[stem])
        h, w = sem_mask.shape
        ann_checks = []

        for ann in anns_by_img[img_id]:
            cat_id = int(ann["category_id"])
            dec = _decode_rle_segmentation(ann["segmentation"], h, w)
            dec_px = int(dec.sum())
            if dec_px == 0:
                continue
            vals, cnts = np.unique(sem_mask[dec], return_counts=True)
            val_counts = {int(v): int(c) for v, c in zip(vals.tolist(), cnts.tolist())}
            match_px = int(val_counts.get(cat_id, 0))

            per_cat_total_px[cat_id] = per_cat_total_px.get(cat_id, 0) + dec_px
            per_cat_match_px[cat_id] = per_cat_match_px.get(cat_id, 0) + match_px
            for v, c in val_counts.items():
                observed_mapping.setdefault(cat_id, {})[v] = (
                    observed_mapping.get(cat_id, {}).get(v, 0) + c
                )

            ann_checks.append(
                {
                    "ann_id": int(ann.get("id", -1)),
                    "category_id": cat_id,
                    "category_name": cat_map.get(cat_id, f"Class-{cat_id}"),
                    "rle_area_px": dec_px,
                    "semantic_pixel_counts": val_counts,
                    "exact_agreement_pct": 100.0 * match_px / dec_px,
                }
            )

        checked_images.append(
            {
                "image_id": int(img_id),
                "stem": stem,
                "subset": subset,
                "mask_file": str(mask_map[stem].relative_to(REPO_ROOT)),
                "annotations_checked": len(ann_checks),
                "annotation_details": ann_checks,
            }
        )

    pixel_id_to_class: dict[str, str] = {"0": "Background"}
    per_cat_summary: dict[str, dict[str, Any]] = {}
    all_confirmed = True
    for cid in sorted(expected_cat_ids):
        total = per_cat_total_px.get(cid, 0)
        matched = per_cat_match_px.get(cid, 0)
        agree_pct = (100.0 * matched / total) if total > 0 else 0.0
        obs = observed_mapping.get(cid, {})
        dominant_pid = max(obs.items(), key=lambda kv: kv[1])[0] if obs else None
        if total == 0 or dominant_pid != cid or agree_pct < 99.0:
            all_confirmed = False
        per_cat_summary[str(cid)] = {
            "category_name": cat_map[cid],
            "rle_pixels_checked": int(total),
            "matching_semantic_pixels": int(matched),
            "agreement_pct": float(agree_pct),
            "observed_semantic_pixel_counts": {str(k): int(v) for k, v in sorted(obs.items())},
            "dominant_pixel_id": int(dominant_pid) if dominant_pid is not None else None,
        }
        if dominant_pid is not None:
            pixel_id_to_class[str(dominant_pid)] = cat_map[cid]

    monolayer_ids = [
        cid for cid, cname in cat_map.items() if "1-layer" in cname.lower()
    ]
    monolayer_id = monolayer_ids[0] if monolayer_ids else 1

    return {
        "total_with_class_jsons": len(all_matches),
        "selected_json": str(coco_path.relative_to(REPO_ROOT)),
        "subset_checked": subset,
        "categories": [{"id": int(c["id"]), "name": str(c["name"])} for c in categories],
        "verified_pixel_id_to_class": pixel_id_to_class,
        "monolayer_pixel_id": int(monolayer_id),
        "exact_one_to_one_confirmed": bool(all_confirmed),
        "per_category_agreement": per_cat_summary,
        "checked_images": checked_images,
    }


# ---------------------------------------------------------------------------
# Section 3: Optical Domain-Shift & Pre-Flight Baseline
# ---------------------------------------------------------------------------

def compute_optical_and_preflight_baseline(
    split_name: str,
    flake_test_records: list[dict[str, Any]],
    sample_size: int = BASELINE_SAMPLE_SIZE,
    seed: int = SEED,
) -> dict[str, Any]:
    """Compute RGB optical contrast, vignetting drop %, and Laplacian variance on test flakes."""
    rng = random.Random(seed)
    sorted_recs = sorted(flake_test_records, key=lambda r: r["stem"])
    if len(sorted_recs) > sample_size:
        sampled = rng.sample(sorted_recs, sample_size)
        sampled.sort(key=lambda r: r["stem"])
    else:
        sampled = sorted_recs

    # Exact pooled pixel-level accumulators per class (float64)
    pooled_n: dict[int, int] = {}
    pooled_sum: dict[int, np.ndarray] = {}
    pooled_sq: dict[int, np.ndarray] = {}
    # Per-image mean contrast accumulators per class
    per_img_means: dict[int, list[np.ndarray]] = {}

    vignetting_drops: list[float] = []
    center_means: list[float] = []
    corner_means: list[float] = []
    lap_vars: list[float] = []
    i_sub_medians: list[np.ndarray] = []

    for rec in tqdm(sampled, desc=f"{split_name}/baseline", leave=False):
        rgb = load_image_rgb_float32(rec["img_path"])  # float32, RGB
        mask = load_mask_unchanged(rec["mask_path"])
        h, w = mask.shape

        # Bare substrate RGB median excluding pure-black [0, 0, 0] pixels if any
        raw_bg = mask == 0
        non_black = np.any(rgb != 0.0, axis=-1)
        bg_mask = raw_bg & non_black
        if not np.any(bg_mask):
            bg_mask = raw_bg
        if np.any(bg_mask):
            i_sub = np.median(rgb[bg_mask], axis=0).astype(np.float32)
            i_sub_safe = np.maximum(i_sub, 1.0)
            i_sub_medians.append(i_sub.astype(np.float64))

            for cls_id in np.unique(mask).tolist():
                cls_id = int(cls_id)
                if cls_id == 0:
                    continue
                i_flake = rgb[mask == cls_id]
                if i_flake.shape[0] == 0:
                    continue
                contrast = (i_sub_safe - i_flake) / i_sub_safe  # RGB float32
                c64 = contrast.astype(np.float64)
                pooled_n[cls_id] = pooled_n.get(cls_id, 0) + int(c64.shape[0])
                pooled_sum[cls_id] = pooled_sum.get(cls_id, np.zeros(3, dtype=np.float64)) + c64.sum(axis=0)
                pooled_sq[cls_id] = pooled_sq.get(cls_id, np.zeros(3, dtype=np.float64)) + np.square(c64).sum(axis=0)
                per_img_means.setdefault(cls_id, []).append(c64.mean(axis=0))

        # Vignetting & Focus on grayscale float32
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)  # float32
        cy0, cy1 = int(round(0.4 * h)), int(round(0.6 * h))
        cx0, cx1 = int(round(0.4 * w)), int(round(0.6 * w))
        ch, cw = max(1, int(round(0.1 * h))), max(1, int(round(0.1 * w)))

        center_bg = gray[cy0:cy1, cx0:cx1][raw_bg[cy0:cy1, cx0:cx1]]
        corner_slices = [
            (slice(0, ch), slice(0, cw)),
            (slice(0, ch), slice(w - cw, w)),
            (slice(h - ch, h), slice(0, cw)),
            (slice(h - ch, h), slice(w - cw, w)),
        ]
        c_vals = []
        for ys, xs in corner_slices:
            patch_bg = gray[ys, xs][raw_bg[ys, xs]]
            if patch_bg.size > 0:
                c_vals.append(float(np.mean(patch_bg)))

        if center_bg.size > 0 and c_vals:
            c_mean = float(np.mean(center_bg))
            k_mean = float(np.mean(c_vals))
            drop_pct = (c_mean - k_mean) / max(c_mean, 1.0) * 100.0
            center_means.append(c_mean)
            corner_means.append(k_mean)
            vignetting_drops.append(drop_pct)

        lap_var = float(cv2.Laplacian(gray.astype(np.float64), cv2.CV_64F).var())
        lap_vars.append(lap_var)

    # Aggregate contrast stats
    contrast_by_class: dict[str, dict[str, Any]] = {}
    for cls_id in sorted(pooled_n.keys()):
        n = pooled_n[cls_id]
        mean_rgb = pooled_sum[cls_id] / n
        var_rgb = np.maximum(pooled_sq[cls_id] / n - np.square(mean_rgb), 0.0)
        std_rgb = np.sqrt(var_rgb)

        img_arr = np.vstack(per_img_means[cls_id])
        img_mean_rgb = img_arr.mean(axis=0)
        img_std_rgb = img_arr.std(axis=0)

        contrast_by_class[str(cls_id)] = {
            "pooled_pixel_count": int(n),
            "image_count": int(img_arr.shape[0]),
            "pooled_mean_rgb": [float(x) for x in mean_rgb],
            "pooled_std_rgb": [float(x) for x in std_rgb],
            "per_image_mean_rgb": [float(x) for x in img_mean_rgb],
            "per_image_std_rgb": [float(x) for x in img_std_rgb],
        }

    if i_sub_medians:
        sub_arr = np.vstack(i_sub_medians)
        sub_summary = {
            "median_rgb": [float(x) for x in np.median(sub_arr, axis=0)],
            "mean_rgb": [float(x) for x in np.mean(sub_arr, axis=0)],
            "std_rgb": [float(x) for x in np.std(sub_arr, axis=0)],
        }
    else:
        sub_summary = {"median_rgb": None, "mean_rgb": None, "std_rgb": None}

    return {
        "sample_size_requested": int(sample_size),
        "sample_size_used": len(sampled),
        "seed": int(seed),
        "substrate_rgb": sub_summary,
        "optical_contrast_rgb": contrast_by_class,
        "vignetting_drop_pct": summarize_distribution(vignetting_drops),
        "center_bg_gray_mean": summarize_distribution(center_means),
        "corner_bg_gray_mean": summarize_distribution(corner_means),
        "laplacian_variance": summarize_distribution(lap_vars),
    }


# ---------------------------------------------------------------------------
# Section 4: Multi-Layer Terrace Adjacency Audit
# ---------------------------------------------------------------------------

def audit_terrace_adjacency(
    split_name: str,
    split_dir: Path,
    monolayer_id: int = 1,
    radius_px: int = ADJACENCY_RADIUS_PX,
    min_area_px: int = ADJACENCY_MIN_AREA_PX,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Audit 1-Layer components touching or within radius_px of thicker terraces on test masks."""
    img_dir = split_dir / "test_images"
    mask_dir = split_dir / "test_semantic_masks"
    img_map, _ = index_files_by_stem(img_dir)
    mask_map, _ = index_files_by_stem(mask_dir)
    matched_stems = sorted(set(img_map.keys()) & set(mask_map.keys()))

    ksize = 2 * radius_px + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))

    total_images = len(matched_stems)
    imgs_with_1l_all = 0
    imgs_adj_all = 0
    inst_1l_all = 0
    inst_adj_all = 0

    imgs_with_1l_ge = 0
    imgs_adj_ge = 0
    inst_1l_ge = 0
    inst_adj_ge = 0

    candidates: list[dict[str, Any]] = []

    for stem in tqdm(matched_stems, desc=f"{split_name}/adjacency", leave=False):
        mask = load_mask_unchanged(mask_map[stem])
        mono_bin = (mask == monolayer_id).astype(np.uint8)
        if not np.any(mono_bin):
            continue

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mono_bin, connectivity=8)
        if num_labels <= 1:
            continue

        areas = stats[1:, cv2.CC_STAT_AREA]
        thicker_bin = (mask > monolayer_id).astype(np.uint8)
        has_thicker = bool(np.any(thicker_bin))
        if has_thicker:
            thicker_dilated = cv2.dilate(thicker_bin, kernel, iterations=1)
            adj_labels = set(np.unique(labels[thicker_dilated > 0]).tolist()) - {0}
        else:
            thicker_dilated = None
            adj_labels = set()

        # All 1-Layer components
        n_all = len(areas)
        n_adj_all = len(adj_labels)
        imgs_with_1l_all += 1
        inst_1l_all += n_all
        inst_adj_all += n_adj_all
        if n_adj_all > 0:
            imgs_adj_all += 1

        # Components with area >= min_area_px
        ge_labels = [lbl for lbl in range(1, num_labels) if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_area_px]
        if ge_labels:
            imgs_with_1l_ge += 1
            inst_1l_ge += len(ge_labels)
            adj_ge = [lbl for lbl in ge_labels if lbl in adj_labels]
            inst_adj_ge += len(adj_ge)
            if adj_ge:
                imgs_adj_ge += 1
                # Keep the largest adjacent 1L component per image as candidate for plotting
                best_lbl = max(adj_ge, key=lambda l: int(stats[l, cv2.CC_STAT_AREA]))
                x = int(stats[best_lbl, cv2.CC_STAT_LEFT])
                y = int(stats[best_lbl, cv2.CC_STAT_TOP])
                bw = int(stats[best_lbl, cv2.CC_STAT_WIDTH])
                bh = int(stats[best_lbl, cv2.CC_STAT_HEIGHT])
                area = int(stats[best_lbl, cv2.CC_STAT_AREA])
                # Identify which thicker classes lie within radius_px of best_lbl
                comp_dilated = cv2.dilate((labels == best_lbl).astype(np.uint8), kernel, iterations=1)
                adj_classes = sorted(
                    int(c) for c in np.unique(mask[(comp_dilated > 0) & (mask > monolayer_id)])
                )
                candidates.append(
                    {
                        "split": split_name,
                        "stem": stem,
                        "img_path": img_map[stem],
                        "mask_path": mask_map[stem],
                        "label_id": int(best_lbl),
                        "area_px": area,
                        "bbox_xywh": [x, y, bw, bh],
                        "adjacent_thicker_classes": adj_classes,
                    }
                )

    summary = {
        "total_test_images": int(total_images),
        "monolayer_pixel_id": int(monolayer_id),
        "dilation_kernel": f"ellipse_radius_{radius_px}px_({ksize}x{ksize})",
        "all_components": {
            "images_with_1L": int(imgs_with_1l_all),
            "images_adjacent": int(imgs_adj_all),
            "pct_of_all_test_images": float(100.0 * imgs_adj_all / total_images) if total_images else 0.0,
            "pct_of_1L_images": float(100.0 * imgs_adj_all / imgs_with_1l_all) if imgs_with_1l_all else 0.0,
            "total_1L_instances": int(inst_1l_all),
            "adjacent_1L_instances": int(inst_adj_all),
            "pct_of_1L_instances": float(100.0 * inst_adj_all / inst_1l_all) if inst_1l_all else 0.0,
        },
        f"area_ge_{min_area_px}_px": {
            "images_with_1L": int(imgs_with_1l_ge),
            "images_adjacent": int(imgs_adj_ge),
            "pct_of_all_test_images": float(100.0 * imgs_adj_ge / total_images) if total_images else 0.0,
            "pct_of_1L_images": float(100.0 * imgs_adj_ge / imgs_with_1l_ge) if imgs_with_1l_ge else 0.0,
            "total_1L_instances": int(inst_1l_ge),
            "adjacent_1L_instances": int(inst_adj_ge),
            "pct_of_1L_instances": float(100.0 * inst_adj_ge / inst_1l_ge) if inst_1l_ge else 0.0,
        },
    }
    return summary, candidates


# ---------------------------------------------------------------------------
# Section 5: Visual Sanity-Check Grids
# ---------------------------------------------------------------------------

def colorize_mask(mask: np.ndarray) -> np.ndarray:
    """Convert semantic label mask to RGB color image using CLASS_COLORS_RGB."""
    h, w = mask.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    out[:, :] = CLASS_COLORS_RGB[0]
    for cls_id in np.unique(mask).tolist():
        cls_id = int(cls_id)
        if cls_id == 0:
            continue
        out[mask == cls_id] = CLASS_COLORS_RGB.get(cls_id, DEFAULT_EXTRA_COLOR)
    return out


def overlay_mask_on_rgb(rgb_float32: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend semi-transparent class-colored mask and crisp 1px contours onto RGB image."""
    base = np.clip(rgb_float32, 0.0, 255.0).copy()
    out = base.copy()
    for cls_id in np.unique(mask).tolist():
        cls_id = int(cls_id)
        if cls_id == 0:
            continue
        color = np.array(CLASS_COLORS_RGB.get(cls_id, DEFAULT_EXTRA_COLOR), dtype=np.float32)
        region = mask == cls_id
        out[region] = (1.0 - alpha) * base[region] + alpha * color
        contours, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if contours:
            out_u8 = np.clip(out, 0, 255).astype(np.uint8)
            cv2.drawContours(
                out_u8,
                contours,
                -1,
                tuple(int(c) for c in color),
                thickness=2,
            )
            out = out_u8.astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def _compute_square_crop(
    bbox_xywh: list[int], img_h: int, img_w: int, min_side: int = 256, pad_factor: float = 2.4
) -> tuple[int, int, int, int]:
    """Compute square crop (y0, y1, x0, x1) centered on bbox and clamped inside image bounds."""
    x, y, bw, bh = bbox_xywh
    cx = x + bw / 2.0
    cy = y + bh / 2.0
    side = max(min_side, int(round(pad_factor * max(bw, bh))))
    side = min(side, img_h, img_w)

    x0 = int(round(cx - side / 2.0))
    y0 = int(round(cy - side / 2.0))
    x0 = max(0, min(x0, img_w - side))
    y0 = max(0, min(y0, img_h - side))
    return y0, y0 + side, x0, x0 + side


def plot_graphene_hml_comparison(
    flake_test_records_by_split: dict[str, list[dict[str, Any]]],
    class_labels: dict[int, str],
    out_path: Path,
) -> list[dict[str, str]]:
    """Save 3x3 comparison grid for Real_GrapheneH / M / L with RGB + GT mask overlays."""
    rng = random.Random(SEED)
    fig, axes = plt.subplots(3, 3, figsize=(15, 10.2), dpi=150)
    selected_info: list[dict[str, str]] = []

    for row_idx, split_name in enumerate(GRAPHENE_SPLITS):
        recs = sorted(flake_test_records_by_split[split_name], key=lambda r: r["stem"])
        large_recs = [r for r in recs if r["total_flake_px"] >= 500]
        pool = large_recs if len(large_recs) >= 3 else recs
        picks = rng.sample(pool, 3)
        picks.sort(key=lambda r: r["stem"])

        for col_idx, rec in enumerate(picks):
            ax = axes[row_idx, col_idx]
            rgb = load_image_rgb_float32(rec["img_path"])
            mask = load_mask_unchanged(rec["mask_path"])
            vis = overlay_mask_on_rgb(rgb, mask, alpha=0.45)

            ax.imshow(vis)
            present = sorted(int(c) for c in np.unique(mask) if c > 0)
            cls_str = ",".join(f"{c}L" for c in present)
            ax.set_title(f"{rec['stem'][:10]}... | classes: [{cls_str}]", fontsize=9.5)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#444444")
                spine.set_linewidth(0.8)
            if col_idx == 0:
                ax.set_ylabel(split_name, fontsize=11, fontweight="bold", labelpad=8)

            selected_info.append({"split": split_name, "stem": rec["stem"]})

    legend_handles = [
        mpatches.Patch(
            facecolor=np.array(CLASS_COLORS_RGB[cid]) / 255.0,
            edgecolor="black",
            linewidth=0.6,
            label=f"{cid}: {class_labels.get(cid, f'{cid}-Layer')}",
        )
        for cid in sorted(k for k in CLASS_COLORS_RGB if k > 0)
    ]
    fig.suptitle(
        "Graphene Domain Comparison: Test Images with Semi-Transparent Ground-Truth Masks (H / M / L)",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=len(legend_handles),
        frameon=True,
        facecolor="#F8F9FA",
        edgecolor="#CCCCCC",
        fontsize=10,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.905])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return selected_info


def plot_adjacent_terraces_examples(
    adj_candidates_by_split: dict[str, list[dict[str, Any]]],
    class_labels: dict[int, str],
    out_path: Path,
) -> list[dict[str, Any]]:
    """Save 6 zoomed examples (2 each from H, M, L): raw RGB crop (left) vs GT mask (right)."""
    rng = random.Random(SEED)
    fig, axes = plt.subplots(3, 4, figsize=(16, 11.2), dpi=150)
    selected_info: list[dict[str, Any]] = []

    for row_idx, split_name in enumerate(GRAPHENE_SPLITS):
        cands = sorted(adj_candidates_by_split[split_name], key=lambda c: c["stem"])
        if len(cands) < 2:
            raise RuntimeError(
                f"Expected at least 2 adjacent 1-Layer (area >= {ADJACENCY_MIN_AREA_PX}) "
                f"test examples for {split_name}, found {len(cands)}."
            )
        preferred = [c for c in cands if c["area_px"] >= 300]
        pool = preferred if len(preferred) >= 2 else cands
        picks = rng.sample(pool, 2)
        picks.sort(key=lambda c: c["stem"])

        for ex_idx, cand in enumerate(picks):
            rgb = load_image_rgb_float32(cand["img_path"])
            mask = load_mask_unchanged(cand["mask_path"])
            h, w = mask.shape
            y0, y1, x0, x1 = _compute_square_crop(cand["bbox_xywh"], h, w)

            rgb_crop = np.clip(rgb[y0:y1, x0:x1], 0, 255).astype(np.uint8)
            mask_crop = colorize_mask(mask[y0:y1, x0:x1])

            col_rgb = ex_idx * 2
            col_msk = ex_idx * 2 + 1
            ax_rgb = axes[row_idx, col_rgb]
            ax_msk = axes[row_idx, col_msk]

            adj_str = ",".join(f"{c}L" for c in cand["adjacent_thicker_classes"])
            short_split = split_name.replace("Real_", "")
            stem_short = cand["stem"][:8]
            header = f"{short_split} | {stem_short}.. | 1L={cand['area_px']}px | adj:{adj_str}"

            ax_rgb.imshow(rgb_crop)
            ax_rgb.set_title(f"{header}\nRaw RGB Crop ({x1 - x0}x{y1 - y0})", fontsize=8.5)
            ax_rgb.set_xticks([])
            ax_rgb.set_yticks([])

            ax_msk.imshow(mask_crop)
            ax_msk.set_title(f"{header}\nGround-Truth Mask", fontsize=8.5)
            ax_msk.set_xticks([])
            ax_msk.set_yticks([])

            for ax in (ax_rgb, ax_msk):
                for spine in ax.spines.values():
                    spine.set_edgecolor("#444444")
                    spine.set_linewidth(0.8)

            selected_info.append(
                {
                    "split": split_name,
                    "stem": cand["stem"],
                    "area_px": cand["area_px"],
                    "adjacent_thicker_classes": cand["adjacent_thicker_classes"],
                    "crop_yx": [y0, y1, x0, x1],
                }
            )

    legend_handles = [
        mpatches.Patch(
            facecolor=np.array(CLASS_COLORS_RGB[0]) / 255.0,
            edgecolor="black",
            linewidth=0.6,
            label="0: Background",
        )
    ] + [
        mpatches.Patch(
            facecolor=np.array(CLASS_COLORS_RGB[cid]) / 255.0,
            edgecolor="black",
            linewidth=0.6,
            label=f"{cid}: {class_labels.get(cid, f'{cid}-Layer')}",
        )
        for cid in sorted(k for k in CLASS_COLORS_RGB if k > 0)
    ]

    fig.suptitle(
        "Adjacent Multi-Layer Terrace Examples (1-Layer area >= 100 px within 5 px of thicker terrace)",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=len(legend_handles),
        frameon=True,
        facecolor="#F8F9FA",
        edgecolor="#CCCCCC",
        fontsize=10,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.908])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return selected_info


# ---------------------------------------------------------------------------
# Terminal summary printing (ASCII-safe for Windows consoles)
# ---------------------------------------------------------------------------

def _fmt_float(val: float | None, digits: int = 2) -> str:
    return "N/A" if val is None else f"{val:.{digits}f}"


def print_summary_tables(results: dict[str, Any]) -> None:
    """Print concise, aligned ASCII summary tables for all analytical sections."""
    sep = "=" * 108
    subsep = "-" * 108

    print(f"\n{sep}")
    print("1. INTEGRITY, SCHEMA & EMPTY-IMAGE AUDIT")
    print(sep)
    hdr = (
        f"{'Split':<15} {'Sub':<5} {'Pairs':>6} {'1:1':<4} {'Ext':<6} "
        f"{'Res (H,W)':<13} {'Vary':<5} {'Ch/Dtype':<11} {'IDs':<12} "
        f"{'Empty':>12} {'Flake':>12}"
    )
    print(hdr)
    print(subsep)
    for split_name, _ in SPLITS:
        sdata = results["splits"][split_name]
        for subset in SUBSETS:
            sub = sdata[subset]
            res_str = ",".join(f"{h}x{w}" for h, w in sub["resolutions_hw"])
            ext_str = ",".join(sub["image_extensions"])
            ch_dt = f"{','.join(map(str, sub['image_channels']))}/{','.join(sub['image_dtypes'])}"
            ids_str = ",".join(map(str, sub["unique_mask_pixel_ids"]))
            empty_s = f"{sub['empty_images']} ({sub['empty_pct']:.1f}%)"
            flake_s = f"{sub['flake_containing_images']} ({sub['flake_containing_pct']:.1f}%)"
            ok_s = "OK" if sub["one_to_one_match"] else "ERR"
            vary_s = "YES" if sub["resolutions_vary"] else "NO"
            print(
                f"{split_name:<15} {subset:<5} {sub['matched_pairs']:>6} {ok_s:<4} {ext_str:<6} "
                f"{res_str:<13} {vary_s:<5} {ch_dt:<11} {ids_str:<12} "
                f"{empty_s:>12} {flake_s:>12}"
            )
            if not sub["one_to_one_match"]:
                print(
                    f"   [WARN] unmatched_img={len(sub['unmatched_image_stems'])}, "
                    f"unmatched_mask={len(sub['unmatched_mask_stems'])}"
                )
            if sub["mask_shape_mismatches"]:
                print(f"   [WARN] mask_shape_mismatches={len(sub['mask_shape_mismatches'])}")

    print(f"\n{sep}")
    print("1b. COCO RLE vs SEMANTIC MASK CLASS-ID VERIFICATION")
    print(sep)
    for split_name, _ in SPLITS:
        ver = results["splits"][split_name]["class_id_verification"]
        cats = ", ".join(f"{c['id']}->{c['name']}" for c in ver["categories"])
        status = "CONFIRMED 1:1" if ver["exact_one_to_one_confirmed"] else "CHECK NEEDED"
        print(f"{split_name:<15} [{status}]  file={ver['selected_json']}")
        print(f"   categories: {cats}")
        agree_parts = []
        for cid, info in ver["per_category_agreement"].items():
            agree_parts.append(
                f"id={cid} ({info['category_name']}): "
                f"{info['matching_semantic_pixels']}/{info['rle_pixels_checked']} px "
                f"({info['agreement_pct']:.2f}%)"
            )
        print("   RLE check : " + " | ".join(agree_parts))

    print(f"\n{sep}")
    print("2. CLASS IMBALANCE (PIXEL %) & CONNECTED-COMPONENT INSTANCE AREAS (PX)")
    print(sep)
    print(
        f"{'Split':<15} {'Sub':<5} {'Cls':<4} {'Pixel %':>9} {'Inst':>7} "
        f"{'Median':>9} {'IQR':>9} {'Min':>8} {'Max':>10}"
    )
    print(subsep)
    for split_name, _ in SPLITS:
        sdata = results["splits"][split_name]
        for subset in SUBSETS:
            sub = sdata[subset]
            for cid_str in sorted(sub["pixel_distribution"].keys(), key=int):
                pct = sub["pixel_distribution"][cid_str]["pct_of_total"]
                if cid_str == "0":
                    print(
                        f"{split_name:<15} {subset:<5} {'BG':<4} {pct:>8.4f}% {'-':>7} "
                        f"{'-':>9} {'-':>9} {'-':>8} {'-':>10}"
                    )
                else:
                    ist = sub["instance_stats"].get(cid_str, {})
                    print(
                        f"{split_name:<15} {subset:<5} {cid_str + 'L':<4} {pct:>8.4f}% "
                        f"{ist.get('instance_count', 0):>7} "
                        f"{_fmt_float(ist.get('area_median_px'), 1):>9} "
                        f"{_fmt_float(ist.get('area_iqr_px'), 1):>9} "
                        f"{_fmt_float(ist.get('area_min_px'), 0):>8} "
                        f"{_fmt_float(ist.get('area_max_px'), 0):>10}"
                    )

    print(f"\n{sep}")
    print("3. OPTICAL DOMAIN-SHIFT (RGB CONTRAST) & PRE-FLIGHT BASELINE (TEST SAMPLE, SEED=42)")
    print(sep)
    print(
        f"{'Split':<15} {'N':>4} {'Sub Med RGB':<18} {'Vig Drop % (mean+/-std)':<25} "
        f"{'LapVar Med (IQR)':<24}"
    )
    print(subsep)
    for split_name, _ in SPLITS:
        bl = results["splits"][split_name]["optical_preflight_baseline"]
        sub_rgb = bl["substrate_rgb"]["median_rgb"]
        sub_s = (
            f"({sub_rgb[0]:.1f},{sub_rgb[1]:.1f},{sub_rgb[2]:.1f})" if sub_rgb else "N/A"
        )
        vd = bl["vignetting_drop_pct"]
        vd_s = f"{_fmt_float(vd['mean'], 2)} +/- {_fmt_float(vd['std'], 2)}%"
        lv = bl["laplacian_variance"]
        lv_s = f"{_fmt_float(lv['median'], 1)} ({_fmt_float(lv['iqr'], 1)})"
        print(
            f"{split_name:<15} {bl['sample_size_used']:>4} {sub_s:<18} {vd_s:<25} {lv_s:<24}"
        )

    print(f"\n{subsep}")
    print("3b. POOLED PIXEL-LEVEL OPTICAL CONTRAST C = (I_sub - I_flake) / max(I_sub, 1.0)  [RGB]")
    print(subsep)
    print(
        f"{'Split':<15} {'Cls':<4} {'Pixels':>10} {'Imgs':>5} "
        f"{'R (mean+/-std)':<20} {'G (mean+/-std)':<20} {'B (mean+/-std)':<20}"
    )
    print(subsep)
    for split_name, _ in SPLITS:
        bl = results["splits"][split_name]["optical_preflight_baseline"]
        for cid_str, info in bl["optical_contrast_rgb"].items():
            m = info["pooled_mean_rgb"]
            s = info["pooled_std_rgb"]
            print(
                f"{split_name:<15} {cid_str + 'L':<4} {info['pooled_pixel_count']:>10} "
                f"{info['image_count']:>5} "
                f"{m[0]:+.4f} +/- {s[0]:.4f}   "
                f"{m[1]:+.4f} +/- {s[1]:.4f}   "
                f"{m[2]:+.4f} +/- {s[2]:.4f}"
            )

    print(f"\n{sep}")
    print("4. MULTI-LAYER TERRACE ADJACENCY AUDIT (TEST SET, 1-LAYER <= 5 px OF THICKER TERRACE)")
    print(sep)
    print(
        f"{'Split':<15} {'Filter':<11} {'TestImgs':>8} {'1L Imgs':>8} {'Adj Imgs':>16} "
        f"{'1L Inst':>8} {'Adj Inst':>16}"
    )
    print(subsep)
    for split_name in GRAPHENE_SPLITS:
        adj = results["terrace_adjacency_audit"][split_name]
        for key, label in [("all_components", "All"), (f"area_ge_{ADJACENCY_MIN_AREA_PX}_px", f">= {ADJACENCY_MIN_AREA_PX}px")]:
            d = adj[key]
            adj_img_s = f"{d['images_adjacent']} ({d['pct_of_1L_images']:.1f}% 1L)"
            adj_inst_s = f"{d['adjacent_1L_instances']} ({d['pct_of_1L_instances']:.1f}%)"
            print(
                f"{split_name:<15} {label:<11} {adj['total_test_images']:>8} "
                f"{d['images_with_1L']:>8} {adj_img_s:>16} "
                f"{d['total_1L_instances']:>8} {adj_inst_s:>16}"
            )
    print(sep)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {
        "seed": SEED,
        "baseline_sample_size": BASELINE_SAMPLE_SIZE,
        "adjacency_radius_px": ADJACENCY_RADIUS_PX,
        "adjacency_min_area_px": ADJACENCY_MIN_AREA_PX,
        "splits": {},
        "terrace_adjacency_audit": {},
        "saved_figures": {},
    }

    flake_test_records_by_split: dict[str, list[dict[str, Any]]] = {}
    monolayer_id_by_split: dict[str, int] = {}
    global_class_labels: dict[int, str] = {}

    for split_name, split_dir in SPLITS:
        print(f"Inspecting {split_name}...")
        split_entry: dict[str, Any] = {"path": str(split_dir.relative_to(REPO_ROOT))}

        for subset in SUBSETS:
            sub_summary, flake_recs = inspect_split_subset(split_name, split_dir, subset)
            split_entry[subset] = sub_summary
            if subset == "test":
                flake_test_records_by_split[split_name] = flake_recs

        ver = verify_coco_rle_mapping(split_name, split_dir)
        split_entry["class_id_verification"] = ver
        monolayer_id_by_split[split_name] = int(ver["monolayer_pixel_id"])
        for c in ver["categories"]:
            global_class_labels.setdefault(int(c["id"]), str(c["name"]))

        bl = compute_optical_and_preflight_baseline(
            split_name,
            flake_test_records_by_split[split_name],
            sample_size=BASELINE_SAMPLE_SIZE,
            seed=SEED,
        )
        split_entry["optical_preflight_baseline"] = bl
        results["splits"][split_name] = split_entry

    # Terrace adjacency audit on graphene test splits
    adj_candidates_by_split: dict[str, list[dict[str, Any]]] = {}
    for split_name, split_dir in SPLITS:
        if split_name not in GRAPHENE_SPLITS:
            continue
        adj_summary, adj_cands = audit_terrace_adjacency(
            split_name,
            split_dir,
            monolayer_id=monolayer_id_by_split[split_name],
            radius_px=ADJACENCY_RADIUS_PX,
            min_area_px=ADJACENCY_MIN_AREA_PX,
        )
        results["terrace_adjacency_audit"][split_name] = adj_summary
        adj_candidates_by_split[split_name] = adj_cands

    # Visual sanity-check grids
    comp_path = OUT_DIR / "graphene_hml_comparison.png"
    comp_picks = plot_graphene_hml_comparison(
        flake_test_records_by_split, global_class_labels, comp_path
    )
    adj_path = OUT_DIR / "adjacent_terraces_examples.png"
    adj_picks = plot_adjacent_terraces_examples(
        adj_candidates_by_split, global_class_labels, adj_path
    )
    results["saved_figures"] = {
        "graphene_hml_comparison": {
            "path": str(comp_path.relative_to(REPO_ROOT)),
            "selected_images": comp_picks,
        },
        "adjacent_terraces_examples": {
            "path": str(adj_path.relative_to(REPO_ROOT)),
            "selected_examples": adj_picks,
        },
    }

    # Save JSON summary
    json_path = OUT_DIR / "dataset_summary.json"
    json_path.write_text(json.dumps(to_native(results), indent=2), encoding="utf-8")

    # Print terminal tables
    print_summary_tables(results)
    print(f"\nSaved JSON   : {json_path}")
    print(f"Saved Figure : {comp_path}")
    print(f"Saved Figure : {adj_path}")


if __name__ == "__main__":
    main()
