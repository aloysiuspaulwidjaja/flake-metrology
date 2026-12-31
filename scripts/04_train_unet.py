"""Train and validate lightweight ResNet18 U-Net on Real_GrapheneH/train (85/15 split).

Never touches the test split. Uses flake-centered 512x512 crops (75% flake-jittered
with 2x 1-Layer oversampling / 25% random & hard-negative bare-substrate crops),
mixed precision (AMP) on RTX 3050 6 GB, and full-tile (1200x1920) validation every epoch.

Outputs:
    - weights/unet/best.pth
    - results/unet/train_val_split.json
    - results/unet/train_metrics.json
    - results/unet/training_curves.png (150 DPI)
    - results/unet/val_predictions_grid.png (150 DPI)
"""

from __future__ import annotations

import functools
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import albumentations as A
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.adapters import ScanTile, ZenodoMaskTerialAdapter
from src.detectors.unet_detector import (
    UnetFlakeDetector,
    build_unet_model,
    pad_to_multiple_of_32,
    preprocess_rgb_to_tensor,
)

# Reproducibility
SEED = 42
SPLIT = "Real_GrapheneH"
SUBSET = "train"
VAL_FRACTION = 0.15

# Model & training hyperparameters
ENCODER_NAME = "resnet18"
NUM_CLASSES = 5
CROP_SIZE = 512
CROPS_PER_EPOCH = 640
BATCH_SIZE = 8
EPOCHS = 30
LR = 3e-4
WEIGHT_DECAY = 1e-4
ETA_MIN = 1e-6
CE_CLASS_WEIGHTS = [0.1, 3.0, 2.0, 2.0, 2.0]
FLAKE_CROP_PROB = 0.75
JITTER_PX = 160
MONO_OVERSAMPLE = 2.0

WEIGHTS_DIR = REPO_ROOT / "weights" / "unet"
BEST_CKPT = WEIGHTS_DIR / "best.pth"
RESULTS_DIR = REPO_ROOT / "results" / "unet"
SPLIT_JSON = RESULTS_DIR / "train_val_split.json"
METRICS_JSON = RESULTS_DIR / "train_metrics.json"
CURVES_FIG = RESULTS_DIR / "training_curves.png"
VAL_GRID_FIG = RESULTS_DIR / "val_predictions_grid.png"

CLASS_COLORS_RGB: dict[int, tuple[int, int, int]] = {
    1: (0, 229, 255),   # 1-Layer: cyan
    2: (255, 214, 0),   # 2-Layer: yellow
    3: (255, 109, 0),   # 3-Layer: orange
    4: (255, 23, 68),   # 4-Layer: red-pink
}
CLASS_NAMES: dict[int, str] = {1: "1-Layer", 2: "2-Layer", 3: "3-Layer", 4: "4-Layer"}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_train_val_split(
    adapter: ZenodoMaskTerialAdapter,
    tiles: list[ScanTile],
    val_fraction: float = VAL_FRACTION,
    seed: int = SEED,
) -> tuple[list[ScanTile], list[ScanTile], dict[str, Any]]:
    """Deterministic stratified 85/15 split by (has_1L, has_2L_4L_only, empty)."""
    strata: dict[str, list[ScanTile]] = {
        "has_1L": [],
        "has_2L_4L_only": [],
        "empty": [],
    }
    for tile in tqdm(tiles, desc="Stratifying train split", leave=False):
        mask = adapter.load_tile_mask(tile)
        if mask is None:
            raise ValueError(f"Missing mask for training tile: {tile.tile_id}")
        if np.any(mask == 1):
            strata["has_1L"].append(tile)
        elif np.any(mask > 0):
            strata["has_2L_4L_only"].append(tile)
        else:
            strata["empty"].append(tile)

    rng = random.Random(seed)
    train_tiles: list[ScanTile] = []
    val_tiles: list[ScanTile] = []
    stratum_summary: dict[str, dict[str, int]] = {}

    for key in ("has_1L", "has_2L_4L_only", "empty"):
        group = sorted(strata[key], key=lambda t: t.tile_id)
        rng.shuffle(group)
        n_val = max(1, int(round(val_fraction * len(group)))) if len(group) > 1 else 0
        v_grp = sorted(group[:n_val], key=lambda t: t.tile_id)
        t_grp = sorted(group[n_val:], key=lambda t: t.tile_id)
        val_tiles.extend(v_grp)
        train_tiles.extend(t_grp)
        stratum_summary[key] = {"total": len(group), "train": len(t_grp), "val": len(v_grp)}

    train_tiles.sort(key=lambda t: t.tile_id)
    val_tiles.sort(key=lambda t: t.tile_id)

    split_record = {
        "split": f"{SPLIT}/{SUBSET}",
        "seed": seed,
        "val_fraction": val_fraction,
        "total_tiles": len(tiles),
        "train_count": len(train_tiles),
        "val_count": len(val_tiles),
        "strata": stratum_summary,
        "train_tile_ids": [t.tile_id for t in train_tiles],
        "val_tile_ids": [t.tile_id for t in val_tiles],
    }
    return train_tiles, val_tiles, split_record


class FlakeCropDataset(Dataset):
    """Flake-centered 512x512 crop sampler with 2x 1-Layer oversampling and hard negatives."""

    def __init__(
        self,
        adapter: ZenodoMaskTerialAdapter,
        tiles: list[ScanTile],
        crop_size: int = CROP_SIZE,
        crops_per_epoch: int = CROPS_PER_EPOCH,
        flake_prob: float = FLAKE_CROP_PROB,
        jitter_px: int = JITTER_PX,
        mono_oversample: float = MONO_OVERSAMPLE,
        seed: int = SEED,
    ) -> None:
        self.adapter = adapter
        self.tiles = tiles
        self.crop_size = crop_size
        self.crops_per_epoch = crops_per_epoch
        self.flake_prob = flake_prob
        self.jitter_px = jitter_px
        self.seed = seed
        self.epoch = 0

        self.aug = A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.RandomBrightnessContrast(
                    brightness_limit=0.12, contrast_limit=0.12, p=0.5
                ),
                A.HueSaturationValue(
                    hue_shift_limit=8, sat_shift_limit=15, val_shift_limit=12, p=0.5
                ),
            ]
        )

        # Pre-index connected-component centroids across training tiles
        self.centroids: list[tuple[int, int, float, float]] = []
        self.weights: list[float] = []
        self.empty_tile_indices: list[int] = []

        for idx, tile in enumerate(tqdm(tiles, desc="Indexing flake centroids", leave=False)):
            mask = adapter.load_tile_mask(tile)
            assert mask is not None
            if int(mask.max()) == 0:
                self.empty_tile_indices.append(idx)
                continue
            for cid in (1, 2, 3, 4):
                binary = (mask == cid).astype(np.uint8)
                if not np.any(binary):
                    continue
                n_lbl, _labels, stats, cents = cv2.connectedComponentsWithStats(
                    binary, connectivity=8
                )
                w_cid = mono_oversample if cid == 1 else 1.0
                for lbl in range(1, n_lbl):
                    if int(stats[lbl, cv2.CC_STAT_AREA]) < 16:
                        continue
                    cx, cy = float(cents[lbl, 0]), float(cents[lbl, 1])
                    self.centroids.append((idx, cid, cx, cy))
                    self.weights.append(w_cid)

        w_arr = np.asarray(self.weights, dtype=np.float64)
        self.probs = w_arr / w_arr.sum() if w_arr.size > 0 else np.array([])

        # Bounded LRU cache for fast repeated sampling without exhausting laptop RAM
        self._load_pair = functools.lru_cache(maxsize=200)(self._load_pair_uncached)

    def _load_pair_uncached(self, tile_idx: int) -> tuple[np.ndarray, np.ndarray]:
        tile = self.tiles[tile_idx]
        rgb = self.adapter.load_tile_image(tile)
        mask = self.adapter.load_tile_mask(tile)
        assert mask is not None
        return rgb, mask

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.crops_per_epoch

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(self.seed + self.epoch * 100003 + index * 997)
        cs = self.crop_size

        if len(self.centroids) > 0 and rng.random() < self.flake_prob:
            c_idx = int(rng.choice(len(self.centroids), p=self.probs))
            tile_idx, _cid, cx, cy = self.centroids[c_idx]
            rgb, mask = self._load_pair(tile_idx)
            h, w = mask.shape
            jx = float(rng.integers(-self.jitter_px, self.jitter_px + 1))
            jy = float(rng.integers(-self.jitter_px, self.jitter_px + 1))
            x0 = int(round(cx + jx - cs / 2.0))
            y0 = int(round(cy + jy - cs / 2.0))
            x0 = max(0, min(x0, w - cs))
            y0 = max(0, min(y0, h - cs))
        else:
            # Hard-negative bare substrate (50% empty tiles, 50% any training tile)
            if self.empty_tile_indices and rng.random() < 0.5:
                tile_idx = int(rng.choice(self.empty_tile_indices))
            else:
                tile_idx = int(rng.integers(0, len(self.tiles)))
            rgb, mask = self._load_pair(tile_idx)
            h, w = mask.shape
            x0 = int(rng.integers(0, w - cs + 1))
            y0 = int(rng.integers(0, h - cs + 1))

        rgb_crop = rgb[y0 : y0 + cs, x0 : x0 + cs].copy()
        mask_crop = mask[y0 : y0 + cs, x0 : x0 + cs].copy()

        transformed = self.aug(image=rgb_crop, mask=mask_crop)
        img_t = preprocess_rgb_to_tensor(transformed["image"])
        mask_t = torch.from_numpy(np.ascontiguousarray(transformed["mask"])).long()
        return img_t, mask_t


@torch.inference_mode()
def validate_full_tiles(
    model: nn.Module,
    val_cache: list[tuple[str, torch.Tensor, np.ndarray]],
    device: torch.device,
) -> dict[str, Any]:
    """Run full-tile (1200x1920) validation and compute exact pooled per-class IoU & Dice."""
    model.eval()
    inter = {cid: 0 for cid in (1, 2, 3, 4)}
    union = {cid: 0 for cid in (1, 2, 3, 4)}
    denom = {cid: 0 for cid in (1, 2, 3, 4)}

    for _tid, inp_chw, gt_mask in val_cache:
        inp = inp_chw.unsqueeze(0).to(device, non_blocking=True)
        inp_pad, h, w = pad_to_multiple_of_32(inp)
        with torch.amp.autocast("cuda"):
            logits = model(inp_pad)
        pred = torch.argmax(logits[:, :, :h, :w], dim=1)[0].cpu().numpy().astype(np.uint8)

        for cid in (1, 2, 3, 4):
            g = gt_mask == cid
            p = pred == cid
            i_px = int(np.sum(g & p))
            g_px = int(np.sum(g))
            p_px = int(np.sum(p))
            inter[cid] += i_px
            union[cid] += g_px + p_px - i_px
            denom[cid] += g_px + p_px

    per_class: dict[str, dict[str, float]] = {}
    ious = []
    dices = []
    for cid in (1, 2, 3, 4):
        iou = float(inter[cid] / union[cid]) if union[cid] > 0 else 0.0
        dice = float(2.0 * inter[cid] / denom[cid]) if denom[cid] > 0 else 0.0
        per_class[f"{cid}L"] = {
            "iou": iou,
            "dice": dice,
            "intersection_px": int(inter[cid]),
            "union_px": int(union[cid]),
        }
        ious.append(iou)
        dices.append(dice)

    macro_iou = float(np.mean(ious))
    macro_dice = float(np.mean(dices))
    score = 0.5 * per_class["1L"]["dice"] + 0.5 * macro_dice
    return {
        "per_class": per_class,
        "iou_1L": per_class["1L"]["iou"],
        "dice_1L": per_class["1L"]["dice"],
        "macro_iou_1_4": macro_iou,
        "macro_dice_1_4": macro_dice,
        "selection_score": float(score),
    }


def overlay_mask_on_rgb(rgb_u8: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend semi-transparent class-colored mask and crisp 2px contours onto RGB image."""
    base = rgb_u8.astype(np.float32)
    out = base.copy()
    for cid in (1, 2, 3, 4):
        region = mask == cid
        if not np.any(region):
            continue
        color = np.array(CLASS_COLORS_RGB[cid], dtype=np.float32)
        out[region] = (1.0 - alpha) * base[region] + alpha * color
        contours, _ = cv2.findContours(
            region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        if contours:
            out_u8 = np.clip(out, 0, 255).astype(np.uint8)
            cv2.drawContours(out_u8, contours, -1, tuple(int(c) for c in color), thickness=2)
            out = out_u8.astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def save_training_curves(history: list[dict[str, Any]], best_epoch: int, out_path: Path) -> None:
    """Plot train loss, val 1L IoU/Dice, and val per-class/macro Dice across epochs."""
    epochs = [h["epoch"] for h in history]
    loss = [h["train_loss"] for h in history]
    iou_1l = [h["val_iou_1L"] for h in history]
    dice_1l = [h["val_dice_1L"] for h in history]
    macro_dice = [h["val_macro_dice_1_4"] for h in history]
    dice_2l = [h["val_per_class"]["2L"]["dice"] for h in history]
    dice_3l = [h["val_per_class"]["3L"]["dice"] for h in history]
    dice_4l = [h["val_per_class"]["4L"]["dice"] for h in history]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=150)

    axes[0].plot(epochs, loss, color="#1F77B4", linewidth=2.0, label="Train Loss")
    axes[0].axvline(best_epoch, color="#D62728", linestyle="--", linewidth=1.2, label=f"Best (ep {best_epoch})")
    axes[0].set_title("Training Loss (0.5 CE + 0.5 Dice)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=9)

    axes[1].plot(epochs, iou_1l, color="#0097A7", linewidth=2.0, label="Val 1L IoU")
    axes[1].plot(epochs, dice_1l, color="#00BCD4", linewidth=2.0, linestyle="-", label="Val 1L Dice")
    axes[1].axvline(best_epoch, color="#D62728", linestyle="--", linewidth=1.2, label=f"Best (ep {best_epoch})")
    axes[1].set_title("Validation 1-Layer IoU & Dice", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=9)

    axes[2].plot(epochs, macro_dice, color="#111111", linewidth=2.3, label="Macro (1L-4L)")
    axes[2].plot(epochs, dice_1l, color="#00BCD4", linewidth=1.3, alpha=0.85, label="1L")
    axes[2].plot(epochs, dice_2l, color="#E6B800", linewidth=1.3, alpha=0.85, label="2L")
    axes[2].plot(epochs, dice_3l, color="#FF6D00", linewidth=1.3, alpha=0.85, label="3L")
    axes[2].plot(epochs, dice_4l, color="#FF1744", linewidth=1.3, alpha=0.85, label="4L")
    axes[2].axvline(best_epoch, color="#D62728", linestyle="--", linewidth=1.2)
    axes[2].set_title("Validation Per-Class & Macro Dice", fontsize=11, fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Dice")
    axes[2].set_ylim(0.0, 1.0)
    axes[2].grid(alpha=0.3)
    axes[2].legend(fontsize=8.5, ncol=2)

    fig.suptitle(
        f"ResNet18 U-Net Training Curves — {SPLIT} (85/15 stratified train/val, full-tile val)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_val_predictions_grid(
    adapter: ZenodoMaskTerialAdapter,
    val_tiles: list[ScanTile],
    ckpt_path: Path,
    device: torch.device,
    out_path: Path,
) -> list[dict[str, Any]]:
    """Reload best.pth via UnetFlakeDetector and plot 5 val 1L tiles (Raw | GT | Pred)."""
    mono_val = []
    for tile in val_tiles:
        mask = adapter.load_tile_mask(tile)
        if mask is not None and np.any(mask == 1):
            mono_val.append(tile)
    mono_val.sort(key=lambda t: t.tile_id)
    rng = random.Random(SEED)
    picks = sorted(rng.sample(mono_val, min(5, len(mono_val))), key=lambda t: t.tile_id)

    detector = UnetFlakeDetector(ckpt_path, device=device)
    rows_info: list[dict[str, Any]] = []

    fig, axes = plt.subplots(len(picks), 3, figsize=(15, 3.25 * len(picks)), dpi=150)
    if len(picks) == 1:
        axes = np.expand_dims(axes, axis=0)

    for r_idx, tile in enumerate(picks):
        rgb = adapter.load_tile_image(tile)
        gt = adapter.load_tile_mask(tile)
        assert gt is not None
        pred, _probs = detector.predict_mask(rgb)

        gt_1l = gt == 1
        pr_1l = pred == 1
        inter = int(np.sum(gt_1l & pr_1l))
        union = int(np.sum(gt_1l | pr_1l))
        denom = int(np.sum(gt_1l) + np.sum(pr_1l))
        iou_1l = float(inter / union) if union > 0 else 1.0
        dice_1l = float(2.0 * inter / denom) if denom > 0 else 1.0

        gt_ov = overlay_mask_on_rgb(rgb, gt, alpha=0.45)
        pr_ov = overlay_mask_on_rgb(rgb, pred, alpha=0.45)

        titles = [
            f"Raw RGB | {tile.tile_id[:10]}..",
            f"GT Mask | 1L px={int(gt_1l.sum())}",
            f"U-Net Pred | 1L IoU={iou_1l:.3f}, Dice={dice_1l:.3f} | 1L px={int(pr_1l.sum())}",
        ]
        for c_idx, (img, title) in enumerate(zip((rgb, gt_ov, pr_ov), titles)):
            ax = axes[r_idx, c_idx]
            ax.imshow(img)
            ax.set_title(title, fontsize=9.2, pad=5)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#444444")
                spine.set_linewidth(0.8)

        rows_info.append(
            {
                "tile_id": tile.tile_id,
                "gt_1L_px": int(gt_1l.sum()),
                "pred_1L_px": int(pr_1l.sum()),
                "iou_1L": iou_1l,
                "dice_1L": dice_1l,
            }
        )

    legend_handles = [
        mpatches.Patch(
            facecolor=np.array(CLASS_COLORS_RGB[cid]) / 255.0,
            edgecolor="black",
            linewidth=0.6,
            label=f"{cid}: {CLASS_NAMES[cid]}",
        )
        for cid in (1, 2, 3, 4)
    ]
    fig.suptitle(
        f"Best ResNet18 U-Net Validation Predictions — {SPLIT}/val (Full-Tile 1200x1920)",
        fontsize=12.5,
        fontweight="bold",
        y=0.988,
    )
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.952),
        ncol=4,
        frameon=True,
        facecolor="#F8F9FA",
        edgecolor="#CCCCCC",
        fontsize=10,
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.915, bottom=0.015, wspace=0.04, hspace=0.20)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return rows_info


def main() -> None:
    seed_everything(SEED)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for U-Net training.")
    device = torch.device("cuda")
    device_name = torch.cuda.get_device_name(0)
    print(f"Training ResNet18 U-Net on {device_name} (torch {torch.__version__}, smp {smp.__version__})")

    # 1. Stratified 85/15 split on Real_GrapheneH/train ONLY
    adapter = ZenodoMaskTerialAdapter()
    scan = adapter.load_scan(SPLIT, subset=SUBSET)
    train_tiles, val_tiles, split_record = build_train_val_split(
        adapter, scan.tiles, val_fraction=VAL_FRACTION, seed=SEED
    )
    SPLIT_JSON.write_text(json.dumps(split_record, indent=2), encoding="utf-8")
    print(
        f"Split saved: {split_record['train_count']} train / {split_record['val_count']} val "
        f"(strata={split_record['strata']})"
    )

    # 2. Build dataset & cache validation tensors
    train_ds = FlakeCropDataset(
        adapter=adapter,
        tiles=train_tiles,
        crop_size=CROP_SIZE,
        crops_per_epoch=CROPS_PER_EPOCH,
        flake_prob=FLAKE_CROP_PROB,
        jitter_px=JITTER_PX,
        mono_oversample=MONO_OVERSAMPLE,
        seed=SEED,
    )
    n_1l_c = sum(1 for c in train_ds.centroids if c[1] == 1)
    print(
        f"Indexed {len(train_ds.centroids)} flake centroids ({n_1l_c} 1L, "
        f"{len(train_ds.centroids) - n_1l_c} 2L-4L) and {len(train_ds.empty_tile_indices)} empty train tiles."
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        drop_last=False,
    )

    val_cache: list[tuple[str, torch.Tensor, np.ndarray]] = []
    for tile in tqdm(val_tiles, desc="Caching val tiles", leave=False):
        rgb = adapter.load_tile_image(tile)
        mask = adapter.load_tile_mask(tile)
        assert mask is not None
        val_cache.append((tile.tile_id, preprocess_rgb_to_tensor(rgb), mask))

    # 3. Model, Loss, Optimizer, AMP
    model = build_unet_model(
        encoder_name=ENCODER_NAME, encoder_weights="imagenet", classes=NUM_CLASSES
    ).to(device)
    ce_weights = torch.tensor(CE_CLASS_WEIGHTS, dtype=torch.float32, device=device)
    ce_loss_fn = nn.CrossEntropyLoss(weight=ce_weights)
    dice_loss_fn = smp.losses.DiceLoss(
        mode="multiclass", classes=[1, 2, 3, 4], from_logits=True
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS, eta_min=ETA_MIN
    )
    scaler = torch.amp.GradScaler("cuda")

    config = {
        "split": f"{SPLIT}/{SUBSET}",
        "seed": SEED,
        "encoder_name": ENCODER_NAME,
        "encoder_weights": "imagenet",
        "classes": NUM_CLASSES,
        "crop_size": CROP_SIZE,
        "crops_per_epoch": CROPS_PER_EPOCH,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "eta_min": ETA_MIN,
        "ce_class_weights": CE_CLASS_WEIGHTS,
        "flake_crop_prob": FLAKE_CROP_PROB,
        "jitter_px": JITTER_PX,
        "mono_oversample": MONO_OVERSAMPLE,
    }

    torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()

    history: list[dict[str, Any]] = []
    best_score = -1.0
    best_epoch = 0
    best_val_metrics: dict[str, Any] = {}

    for epoch in range(1, EPOCHS + 1):
        t_ep = time.perf_counter()
        train_ds.set_epoch(epoch)
        model.train()
        running_loss = 0.0
        n_batches = 0

        for imgs, masks in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                logits = model(imgs)
                loss = 0.5 * ce_loss_fn(logits, masks) + 0.5 * dice_loss_fn(logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            n_batches += 1

        train_loss = running_loss / max(1, n_batches)
        val_m = validate_full_tiles(model, val_cache, device)
        cur_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        ep_s = float(time.perf_counter() - t_ep)

        is_best = val_m["selection_score"] > best_score
        if is_best:
            best_score = float(val_m["selection_score"])
            best_epoch = epoch
            best_val_metrics = val_m
            torch.save(
                {
                    "epoch": epoch,
                    "best_score": best_score,
                    "val_metrics": val_m,
                    "config": config,
                    "model_state_dict": model.state_dict(),
                },
                str(BEST_CKPT),
            )

        history.append(
            {
                "epoch": epoch,
                "lr": cur_lr,
                "train_loss": float(train_loss),
                "epoch_time_s": ep_s,
                "val_iou_1L": val_m["iou_1L"],
                "val_dice_1L": val_m["dice_1L"],
                "val_macro_iou_1_4": val_m["macro_iou_1_4"],
                "val_macro_dice_1_4": val_m["macro_dice_1_4"],
                "selection_score": val_m["selection_score"],
                "val_per_class": val_m["per_class"],
                "is_best": bool(is_best),
            }
        )
        star = " *BEST*" if is_best else ""
        print(
            f"Ep {epoch:02d}/{EPOCHS} | lr={cur_lr:.2e} | loss={train_loss:.4f} | "
            f"1L IoU={val_m['iou_1L']:.3f} Dice={val_m['dice_1L']:.3f} | "
            f"MacroDice={val_m['macro_dice_1_4']:.3f} | score={val_m['selection_score']:.3f} | "
            f"{ep_s:.1f}s{star}",
            flush=True,
        )

    total_time_s = float(time.perf_counter() - t_start)
    peak_vram_alloc_mb = float(torch.cuda.max_memory_allocated() / (1024.0 ** 2))
    peak_vram_resv_mb = float(torch.cuda.max_memory_reserved() / (1024.0 ** 2))

    # 4. Visual QA & JSON export
    save_training_curves(history, best_epoch, CURVES_FIG)
    val_grid_info = save_val_predictions_grid(
        adapter, val_tiles, BEST_CKPT, device, VAL_GRID_FIG
    )

    metrics_payload = {
        "config": config,
        "hardware": {
            "device_name": device_name,
            "torch_version": str(torch.__version__),
            "smp_version": str(smp.__version__),
            "albumentations_version": str(A.__version__),
            "peak_train_vram_allocated_mb": round(peak_vram_alloc_mb, 2),
            "peak_train_vram_reserved_mb": round(peak_vram_resv_mb, 2),
            "total_train_time_s": round(total_time_s, 2),
        },
        "best_epoch": int(best_epoch),
        "best_selection_score": float(best_score),
        "best_val_metrics": best_val_metrics,
        "val_grid_tiles": val_grid_info,
        "history": history,
        "artifacts": {
            "checkpoint": str(BEST_CKPT.relative_to(REPO_ROOT)),
            "split_json": str(SPLIT_JSON.relative_to(REPO_ROOT)),
            "training_curves": str(CURVES_FIG.relative_to(REPO_ROOT)),
            "val_predictions_grid": str(VAL_GRID_FIG.relative_to(REPO_ROOT)),
        },
    }
    METRICS_JSON.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    # 5. Summary table
    sep = "=" * 78
    print(f"\n{sep}")
    print(f"BEST RESNET18 U-NET VALIDATION METRICS (Epoch {best_epoch}/{EPOCHS}, {SPLIT} val)")
    print(sep)
    print(f"{'Class':<10} {'IoU':>10} {'Dice':>10} {'Inter px':>12} {'Union px':>12}")
    print("-" * 78)
    for cid in (1, 2, 3, 4):
        key = f"{cid}L"
        pc = best_val_metrics["per_class"][key]
        print(
            f"{key:<10} {pc['iou']:>10.4f} {pc['dice']:>10.4f} "
            f"{pc['intersection_px']:>12} {pc['union_px']:>12}"
        )
    print("-" * 78)
    print(
        f"{'Macro 1-4':<10} {best_val_metrics['macro_iou_1_4']:>10.4f} "
        f"{best_val_metrics['macro_dice_1_4']:>10.4f}"
    )
    print(f"Selection Score : {best_score:.4f} (0.5 * 1L_Dice + 0.5 * Macro_Dice)")
    print(f"Peak Train VRAM : {peak_vram_alloc_mb:.1f} MB allocated ({peak_vram_resv_mb:.1f} MB reserved)")
    print(f"Total Train Time: {total_time_s:.1f} s ({total_time_s / 60.0:.2f} min)")
    print(sep)
    print(f"Saved ckpt   : {BEST_CKPT}")
    print(f"Saved JSON   : {METRICS_JSON}")
    print(f"Saved curves : {CURVES_FIG}")
    print(f"Saved grid   : {VAL_GRID_FIG}")


if __name__ == "__main__":
    main()
