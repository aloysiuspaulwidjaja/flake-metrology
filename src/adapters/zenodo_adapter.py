"""Zenodo MaskTerial dataset adapter implementing the Layer 0 MicroscopeAdapter contract."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.adapters.base import MicroscopeAdapter, ScanFolder, ScanTile

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = REPO_ROOT / "data" / "raw"

SPLIT_REGISTRY: dict[str, tuple[str, str]] = {
    "Real_GrapheneH": ("graphene/Real_GrapheneH", "graphene"),
    "Real_GrapheneM": ("graphene/Real_GrapheneM", "graphene"),
    "Real_GrapheneL": ("graphene/Real_GrapheneL", "graphene"),
    "Real_hBN_Thin": ("hbn/Real_hBN_Thin", "hbn"),
}


def _load_uuid_to_set_map(meta_dir: Path, subset: str) -> tuple[dict[str, str], dict[str, Any]]:
    """Load meta_data/{subset}_set_name_to_uuid.json if present."""
    uuid_to_set: dict[str, str] = {}
    folder_meta: dict[str, Any] = {}

    uuid_json = meta_dir / f"{subset}_set_name_to_uuid.json"
    if uuid_json.is_file():
        data = json.loads(uuid_json.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            folder_meta["metadata_file"] = str(uuid_json)
            folder_meta["acquisition_sets"] = sorted(data.keys())
            for set_name, filenames in data.items():
                if not isinstance(filenames, list):
                    continue
                for fn in filenames:
                    stem = Path(str(fn)).stem
                    uuid_to_set[stem] = str(set_name)

    graphene_meta = meta_dir / "Graphene_meta.json"
    if graphene_meta.is_file():
        data = json.loads(graphene_meta.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            folder_meta["graphene_meta_file"] = str(graphene_meta)
            subset_key = f"{subset} sets"
            if subset_key in data:
                folder_meta["acquisition_sets"] = list(data[subset_key])

    return uuid_to_set, folder_meta


class ZenodoMaskTerialAdapter(MicroscopeAdapter):
    """Adapter for Zenodo 15765514 MaskTerial real graphene (H/M/L) and hBN Thin splits."""

    def __init__(self, data_root: Path | str = DEFAULT_DATA_ROOT) -> None:
        self.data_root = Path(data_root)

    def available_splits(self) -> list[str]:
        """Return registered dataset split names."""
        return list(SPLIT_REGISTRY.keys())

    def load_scan(
        self,
        split: str,
        subset: str = "test",
        exclude_stems: set[str] | None = None,
    ) -> ScanFolder:
        """Load a split/subset as a ScanFolder matching image and semantic mask stems."""
        if split not in SPLIT_REGISTRY:
            raise ValueError(
                f"Unknown split '{split}'. Expected one of {sorted(SPLIT_REGISTRY.keys())}."
            )
        if subset not in ("train", "test"):
            raise ValueError(f"Unknown subset '{subset}'. Expected 'train' or 'test'.")

        rel_path, material = SPLIT_REGISTRY[split]
        split_dir = self.data_root / rel_path
        img_dir = split_dir / f"{subset}_images"
        mask_dir = split_dir / f"{subset}_semantic_masks"
        meta_dir = split_dir / "meta_data"

        if not img_dir.is_dir():
            raise FileNotFoundError(f"Image directory not found: {img_dir}")

        img_by_stem = {
            p.stem: p for p in sorted(img_dir.iterdir()) if p.is_file()
        }
        mask_by_stem = (
            {p.stem: p for p in sorted(mask_dir.iterdir()) if p.is_file()}
            if mask_dir.is_dir()
            else {}
        )

        uuid_to_set, folder_meta = _load_uuid_to_set_map(meta_dir, subset)
        excluded = set(exclude_stems) if exclude_stems else set()

        tiles: list[ScanTile] = []
        skipped_excluded = 0
        for stem in sorted(img_by_stem.keys()):
            if stem in excluded:
                skipped_excluded += 1
                continue
            tile_meta: dict[str, Any] = {}
            if stem in uuid_to_set:
                tile_meta["uuid"] = stem
                tile_meta["set_name"] = uuid_to_set[stem]
            tiles.append(
                ScanTile(
                    tile_id=stem,
                    split=split,
                    subset=subset,
                    image_path=img_by_stem[stem],
                    mask_path=mask_by_stem.get(stem),
                    material=material,
                    metadata=tile_meta,
                )
            )

        folder_meta.update(
            {
                "split": split,
                "subset": subset,
                "total_images_on_disk": len(img_by_stem),
                "total_masks_on_disk": len(mask_by_stem),
                "excluded_stems_applied": skipped_excluded,
                "uuid_metadata_matched": sum(1 for t in tiles if "set_name" in t.metadata),
            }
        )
        return ScanFolder(
            name=f"{split}/{subset}",
            root_dir=split_dir,
            material=material,
            tiles=tiles,
            metadata=folder_meta,
        )
