"""Cross-split and within-split duplicate & leakage audit across Real_GrapheneH/M/L.

Checks three signals:
    1. Shared UUID/stems (image filenames and meta_data/*_name_to_uuid.json).
    2. Exact file MD5 hash.
    3. Perceptual fingerprint: 16x16 zero-mean unit-norm grayscale cosine similarity >= 0.995
       verified by 64x64 grayscale pixel MAE < 3.0.

Outputs:
    - Terminal ASCII tables
    - results/eda/duplicate_audit.json
"""

from __future__ import annotations

import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import numpy as np
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

OUT_PATH = REPO_ROOT / "results" / "eda" / "duplicate_audit.json"
SPLITS: list[tuple[str, Path]] = [
    ("Real_GrapheneH", REPO_ROOT / "data" / "raw" / "graphene" / "Real_GrapheneH"),
    ("Real_GrapheneM", REPO_ROOT / "data" / "raw" / "graphene" / "Real_GrapheneM"),
    ("Real_GrapheneL", REPO_ROOT / "data" / "raw" / "graphene" / "Real_GrapheneL"),
]
SUBSETS = ["train", "test"]
MAX_WORKERS = 8
COSINE_THRESH = 0.995
MAE_THRESH = 3.0


def _load_meta_uuid_map(split_dir: Path, subset: str) -> tuple[dict[str, str], set[str]]:
    """Return (uuid_stem -> set_name, set_names) from meta_data/*_name_to_uuid.json if present."""
    uuid_to_set: dict[str, str] = {}
    set_names: set[str] = set()
    meta_dir = split_dir / "meta_data"
    if not meta_dir.is_dir():
        return uuid_to_set, set_names

    candidate = meta_dir / f"{subset}_set_name_to_uuid.json"
    if candidate.is_file():
        data = json.loads(candidate.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for sname, files in data.items():
                set_names.add(str(sname))
                if isinstance(files, list):
                    for fn in files:
                        uuid_to_set[Path(str(fn)).stem] = str(sname)

    gmeta = meta_dir / "Graphene_meta.json"
    if gmeta.is_file():
        data = json.loads(gmeta.read_text(encoding="utf-8"))
        key = f"{subset} sets"
        if isinstance(data, dict) and isinstance(data.get(key), list):
            for sname in data[key]:
                set_names.add(str(sname))

    return uuid_to_set, set_names


def _fingerprint_one(item: dict[str, Any]) -> dict[str, Any]:
    path: Path = item["path"]
    raw_bytes = path.read_bytes()
    md5 = hashlib.md5(raw_bytes).hexdigest()

    img_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise IOError(f"Failed to read image: {path}")
    img_rgb_f32 = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    gray_f32 = cv2.cvtColor(img_rgb_f32, cv2.COLOR_RGB2GRAY)

    g16 = cv2.resize(gray_f32, (16, 16), interpolation=cv2.INTER_AREA).ravel()
    g16_centered = g16 - float(np.mean(g16))
    norm = float(np.linalg.norm(g16_centered))
    fp16 = (g16_centered / norm) if norm > 1e-8 else np.zeros_like(g16_centered)

    g64 = cv2.resize(gray_f32, (64, 64), interpolation=cv2.INTER_AREA)

    return {
        "split": item["split"],
        "subset": item["subset"],
        "stem": path.stem,
        "path": str(path.relative_to(REPO_ROOT)),
        "set_name": item["set_name"],
        "md5": md5,
        "fp16": fp16.astype(np.float32),
        "g64": g64.astype(np.float32),
    }


def _short_split(name: str) -> str:
    return name.replace("Real_Graphene", "")


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # 1. Gather records and metadata UUID maps
    items: list[dict[str, Any]] = []
    split_counts: dict[str, dict[str, int]] = {}
    meta_sets_by_split_subset: dict[str, set[str]] = {}
    meta_uuids_by_split_subset: dict[str, set[str]] = {}

    for split_name, split_dir in SPLITS:
        split_counts[split_name] = {}
        for subset in SUBSETS:
            uuid_to_set, set_names = _load_meta_uuid_map(split_dir, subset)
            key = f"{split_name}/{subset}"
            meta_sets_by_split_subset[key] = set_names
            meta_uuids_by_split_subset[key] = set(uuid_to_set.keys())

            img_dir = split_dir / f"{subset}_images"
            files = sorted(p for p in img_dir.iterdir() if p.is_file())
            split_counts[split_name][subset] = len(files)
            for p in files:
                items.append(
                    {
                        "split": split_name,
                        "subset": subset,
                        "path": p,
                        "set_name": uuid_to_set.get(p.stem),
                    }
                )

    print(f"Scanning {len(items)} images across Real_GrapheneH/M/L (train + test)...")
    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for rec in tqdm(ex.map(_fingerprint_one, items), total=len(items), desc="Fingerprinting"):
            records.append(rec)

    n = len(records)
    fp_mat = np.vstack([r["fp16"] for r in records]).astype(np.float32)
    g64_arr = np.stack([r["g64"] for r in records], axis=0).astype(np.float32)

    # 2. Candidate pairs from all 3 signals
    candidate_pairs: dict[tuple[int, int], set[str]] = {}
    pair_cos: dict[tuple[int, int], float] = {}
    pair_mae: dict[tuple[int, int], float] = {}

    # Signal 1: Shared filename UUID/stem
    by_stem: dict[str, list[int]] = {}
    for idx, r in enumerate(records):
        by_stem.setdefault(r["stem"], []).append(idx)
    for idxs in by_stem.values():
        if len(idxs) > 1:
            for a in range(len(idxs)):
                for b in range(a + 1, len(idxs)):
                    i, j = (idxs[a], idxs[b]) if idxs[a] < idxs[b] else (idxs[b], idxs[a])
                    candidate_pairs.setdefault((i, j), set()).add("shared_stem")

    # Signal 2: Exact file MD5 hash
    by_md5: dict[str, list[int]] = {}
    for idx, r in enumerate(records):
        by_md5.setdefault(r["md5"], []).append(idx)
    for idxs in by_md5.values():
        if len(idxs) > 1:
            for a in range(len(idxs)):
                for b in range(a + 1, len(idxs)):
                    i, j = (idxs[a], idxs[b]) if idxs[a] < idxs[b] else (idxs[b], idxs[a])
                    candidate_pairs.setdefault((i, j), set()).add("md5")

    # Signal 3: Perceptual 16x16 cosine >= 0.995 -> verify 64x64 MAE < 3.0
    print("Computing full pairwise 16x16 cosine similarity matrix...")
    sim_mat = fp_mat @ fp_mat.T
    ii, jj = np.where(np.triu(sim_mat, k=1) >= COSINE_THRESH)
    print(f"Verifying {len(ii)} candidate perceptual pairs with 64x64 MAE < {MAE_THRESH}...")
    for i, j in tqdm(zip(ii.tolist(), jj.tolist()), total=len(ii), desc="MAE verify"):
        mae = float(np.mean(np.abs(g64_arr[i] - g64_arr[j])))
        cos_val = float(sim_mat[i, j])
        if mae < MAE_THRESH:
            candidate_pairs.setdefault((i, j), set()).add("perceptual")
            pair_cos[(i, j)] = cos_val
            pair_mae[(i, j)] = mae
        elif (i, j) in candidate_pairs:
            pair_cos[(i, j)] = cos_val
            pair_mae[(i, j)] = mae

    # Ensure cosine & MAE populated for all matched pairs (even if cosine < 0.995)
    for (i, j) in candidate_pairs:
        if (i, j) not in pair_cos:
            pair_cos[(i, j)] = float(sim_mat[i, j])
            pair_mae[(i, j)] = float(np.mean(np.abs(g64_arr[i] - g64_arr[j])))

    # 3. Also audit metadata UUID overlaps & acquisition set overlaps
    meta_uuid_cross_split: dict[str, int] = {}
    shared_meta_sets: dict[str, list[str]] = {}
    split_names = [s for s, _ in SPLITS]
    for a in range(len(split_names)):
        for b in range(a + 1, len(split_names)):
            sa, sb = split_names[a], split_names[b]
            key = f"{sa} vs {sb}"
            uuids_a = meta_uuids_by_split_subset[f"{sa}/train"] | meta_uuids_by_split_subset[f"{sa}/test"]
            uuids_b = meta_uuids_by_split_subset[f"{sb}/train"] | meta_uuids_by_split_subset[f"{sb}/test"]
            meta_uuid_cross_split[key] = len(uuids_a & uuids_b)

            sets_a = meta_sets_by_split_subset[f"{sa}/train"] | meta_sets_by_split_subset[f"{sa}/test"]
            sets_b = meta_sets_by_split_subset[f"{sb}/train"] | meta_sets_by_split_subset[f"{sb}/test"]
            shared_meta_sets[key] = sorted(sets_a & sets_b)

    # 4. Organize pair records & exclusion dicts
    within_pairs: list[dict[str, Any]] = []
    cross_pairs: list[dict[str, Any]] = []

    within_stats: dict[str, dict[str, int]] = {
        s: {"train-train": 0, "test-test": 0, "train-test": 0, "total": 0, "md5": 0, "perceptual": 0, "shared_stem": 0}
        for s in split_names
    }
    cross_order = [
        ("Real_GrapheneH", "Real_GrapheneM"),
        ("Real_GrapheneH", "Real_GrapheneL"),
        ("Real_GrapheneM", "Real_GrapheneL"),
    ]
    cross_stats: dict[str, dict[str, int]] = {
        f"{_short_split(a)} vs {_short_split(b)}": {
            "total": 0,
            "shared_stem": 0,
            "md5": 0,
            "perceptual": 0,
            "train-train": 0,
            "train-test": 0,
            "test-train": 0,
            "test-test": 0,
        }
        for a, b in cross_order
    }
    pair_key_map = {(a, b): f"{_short_split(a)} vs {_short_split(b)}" for a, b in cross_order}
    rank = {s: idx for idx, s in enumerate(split_names)}

    exclude_global: dict[str, dict[str, set[str]]] = {
        s: {"train": set(), "test": set()} for s in split_names
    }
    exclude_directed: dict[str, dict[str, set[str]]] = {}
    for a in split_names:
        for b in split_names:
            if a != b:
                exclude_directed[f"{a}->{b}"] = {"train": set(), "test": set()}

    for (i, j), sigs in sorted(candidate_pairs.items()):
        ra, rb = records[i], records[j]
        # Canonicalize order by split rank (H < M < L)
        if rank[ra["split"]] > rank[rb["split"]]:
            ra, rb = rb, ra

        sig_list = sorted(sigs)
        rec_out = {
            "split_a": ra["split"],
            "subset_a": ra["subset"],
            "stem_a": ra["stem"],
            "path_a": ra["path"],
            "set_name_a": ra["set_name"],
            "split_b": rb["split"],
            "subset_b": rb["subset"],
            "stem_b": rb["stem"],
            "path_b": rb["path"],
            "set_name_b": rb["set_name"],
            "signals": sig_list,
            "same_stem": "shared_stem" in sigs,
            "same_md5": "md5" in sigs,
            "perceptual_match": "perceptual" in sigs,
            "cosine_sim_16x16": round(pair_cos[(i, j)], 6),
            "mae_64x64": round(pair_mae[(i, j)], 4),
        }

        if ra["split"] == rb["split"]:
            within_pairs.append(rec_out)
            ws = within_stats[ra["split"]]
            ws["total"] += 1
            sub_pair = "-".join(sorted([ra["subset"], rb["subset"]]))
            # map 'test-train' -> 'train-test'
            if sub_pair == "test-train":
                sub_pair = "train-test"
            ws[sub_pair] += 1
            for s in sig_list:
                ws[s] += 1
        else:
            cross_pairs.append(rec_out)
            ck = pair_key_map[(ra["split"], rb["split"])]
            cs = cross_stats[ck]
            cs["total"] += 1
            cs[f"{ra['subset']}-{rb['subset']}"] += 1
            for s in sig_list:
                cs[s] += 1

            # Global cross-split exclusion (both sides)
            exclude_global[ra["split"]][ra["subset"]].add(ra["stem"])
            exclude_global[rb["split"]][rb["subset"]].add(rb["stem"])

            # Directed cross-domain evaluation exclusion (eval stems overlapping train split)
            exclude_directed[f"{ra['split']}->{rb['split']}"][rb["subset"]].add(rb["stem"])
            exclude_directed[f"{rb['split']}->{ra['split']}"][ra["subset"]].add(ra["stem"])

    # Compute unique leaking stem counts
    unique_excl_counts = {
        s: {
            "train": len(exclude_global[s]["train"]),
            "test": len(exclude_global[s]["test"]),
        }
        for s in split_names
    }

    payload = {
        "parameters": {
            "splits_scanned": split_names,
            "total_images_scanned": len(records),
            "split_image_counts": split_counts,
            "cosine_threshold_16x16": COSINE_THRESH,
            "mae_threshold_64x64": MAE_THRESH,
        },
        "summary": {
            "within_split": within_stats,
            "cross_split": cross_stats,
            "total_within_split_pairs": len(within_pairs),
            "total_cross_split_pairs": len(cross_pairs),
            "unique_stems_excluded_per_split": unique_excl_counts,
            "metadata_uuid_overlap_counts": meta_uuid_cross_split,
        },
        "shared_metadata_sets": shared_meta_sets,
        "exclude_for_cross_domain_eval": {
            s: {
                "train": sorted(exclude_global[s]["train"]),
                "test": sorted(exclude_global[s]["test"]),
            }
            for s in split_names
        },
        "exclude_by_directed_pair": {
            k: {
                "train": sorted(v["train"]),
                "test": sorted(v["test"]),
            }
            for k, v in sorted(exclude_directed.items())
        },
        "within_split_pairs": within_pairs,
        "cross_split_pairs": cross_pairs,
    }

    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # 5. Print concise ASCII summary tables
    sep = "=" * 98
    subsep = "-" * 98
    print(f"\n{sep}")
    print(f"DUPLICATE & LEAKAGE AUDIT  (total scanned = {len(records)} images)")
    print(sep)
    print("Within-Split Exact / Near-Duplicate Pairs:")
    print(f"{'Split':<16} {'Total':>6} {'Stem':>6} {'MD5':>6} {'Percep':>7} {'tr-tr':>6} {'te-te':>6} {'tr-te':>6}")
    print(subsep)
    for s in split_names:
        ws = within_stats[s]
        print(
            f"{s:<16} {ws['total']:>6} {ws['shared_stem']:>6} {ws['md5']:>6} {ws['perceptual']:>7} "
            f"{ws['train-train']:>6} {ws['test-test']:>6} {ws['train-test']:>6}"
        )

    print(f"\nCross-Split Exact / Near-Duplicate Pairs (first=row left, second=row right):")
    print(
        f"{'Pair':<10} {'Total':>6} {'Stem':>6} {'MD5':>6} {'Percep':>7} "
        f"{'tr-tr':>6} {'tr-te':>6} {'te-tr':>6} {'te-te':>6} {'MetaSets':>9}"
    )
    print(subsep)
    for a, b in cross_order:
        ck = pair_key_map[(a, b)]
        cs = cross_stats[ck]
        ms_count = len(shared_meta_sets[f"{a} vs {b}"])
        print(
            f"{ck:<10} {cs['total']:>6} {cs['shared_stem']:>6} {cs['md5']:>6} {cs['perceptual']:>7} "
            f"{cs['train-train']:>6} {cs['train-test']:>6} {cs['test-train']:>6} {cs['test-test']:>6} {ms_count:>9}"
        )

    print(f"\nUnique Stems Flagged for Cross-Domain Eval Exclusion:")
    print(f"{'Split':<16} {'train_excl':>12} {'train_total':>12} {'test_excl':>12} {'test_total':>12}")
    print(subsep)
    for s in split_names:
        print(
            f"{s:<16} {unique_excl_counts[s]['train']:>12} {split_counts[s]['train']:>12} "
            f"{unique_excl_counts[s]['test']:>12} {split_counts[s]['test']:>12}"
        )

    for pair_name, sets in shared_meta_sets.items():
        if sets:
            print(f"\nShared acquisition sets ({pair_name}): {sets}")

    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
