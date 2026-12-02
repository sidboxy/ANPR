"""Single-vehicle-class subsets of the unified dataset (e.g. cars and their plates only).

The master dataset (``data/processed/np1``) keeps the full taxonomy so that review decisions
are made once. A subset is a derived, disposable view that is rebuilt after every review:

* images whose **plate owner** is the chosen class (after review, if decisions were applied);
* labels reduced to that class plus ``plate`` and re-indexed (``car`` = 0, ``plate`` = 1);
* other vehicle boxes removed (they become background) and counted, so the effect is visible;
* split assignments copied from the master, so the grouped, leakage-free split is preserved.

Images are hard-linked when possible (no extra disk space), otherwise copied.
"""

from __future__ import annotations

import os
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import pandas as pd

from anpr.classes import CLASS_NAMES, CLASS_TO_ID
from anpr.data.split import SPLIT_NAMES
from anpr.data.yolo_io import (
    YoloRow,
    format_yolo_rows,
    read_yolo_labels,
    write_dataset_yaml,
    write_split_lists,
)

#: Class list of the car-only subset; the index is the new YOLO class id.
CAR_SUBSET_CLASSES: Tuple[str, ...] = ("car", "plate")


@dataclass
class SubsetStats:
    """What :func:`build_class_subset` kept and removed.

    Attributes:
        images: Images in the subset, per tier.
        excluded_owner_classes: Master images left out, per plate-owner class (``none`` = no
            owner) - only images in the requested tiers are counted.
        kept_boxes: Boxes written, per class.
        removed_boxes: Boxes removed from kept images, per original class.
    """

    images: Dict[str, int] = field(default_factory=dict)
    excluded_owner_classes: Dict[str, int] = field(default_factory=dict)
    kept_boxes: Dict[str, int] = field(default_factory=dict)
    removed_boxes: Dict[str, int] = field(default_factory=dict)


def remap_rows(rows: Sequence[YoloRow], id_map: Dict[int, int]) -> Tuple[List[YoloRow], List[int]]:
    """Keep rows whose class is in ``id_map`` (re-indexed); return ``(kept, removed_ids)``."""
    kept: List[YoloRow] = []
    removed: List[int] = []
    for cls, *geom in rows:
        if cls in id_map:
            kept.append((id_map[cls], *geom))  # type: ignore[arg-type]
        else:
            removed.append(cls)
    return kept, removed


def select_owner_class(
    manifest: pd.DataFrame, owner_class: str, tiers: Sequence[str]
) -> pd.DataFrame:
    """Rows in ``tiers`` whose plate owner is ``owner_class`` and that belong to a split."""
    mask = (
        (manifest["owner_class"] == owner_class)
        & manifest["tier"].isin(tiers)
        & manifest["split"].isin(SPLIT_NAMES)
    )
    return manifest[mask].copy()


def _link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def build_class_subset(
    src_dir: Path,
    out_dir: Path,
    manifest: pd.DataFrame,
    class_names: Sequence[str] = CAR_SUBSET_CLASSES,
    owner_class: str = "car",
    tiers: Sequence[str] = ("accept", "review"),
) -> Tuple[pd.DataFrame, SubsetStats]:
    """Build a subset dataset in ``out_dir`` (its ``images/`` and ``labels/`` are recreated).

    Args:
        src_dir: Master dataset directory (``images/``, ``labels/``).
        out_dir: Subset directory; must differ from ``src_dir``.
        manifest: Master manifest with ``split`` (reviewed manifest if available).
        class_names: Classes kept, in their new id order; must include ``plate``.
        owner_class: Plate-owner class an image must have to be included.
        tiers: Tiers included (``review`` = still awaiting human review).

    Returns:
        ``(subset_manifest, stats)``. The manifest is also written to
        ``out_dir/manifest_splits.csv``; ``splits/*.txt`` and ``dataset.yaml`` are written too.

    Raises:
        ValueError: If ``out_dir`` is ``src_dir`` or ``plate`` is not in ``class_names``.
    """
    src_dir, out_dir = Path(src_dir), Path(out_dir)
    if src_dir.resolve() == out_dir.resolve():
        raise ValueError("out_dir must differ from src_dir")
    if "plate" not in class_names:
        raise ValueError("class_names must include 'plate'")
    id_map = {CLASS_TO_ID[name]: new_id for new_id, name in enumerate(class_names)}

    for sub in ("images", "labels"):
        shutil.rmtree(out_dir / sub, ignore_errors=True)
        (out_dir / sub).mkdir(parents=True)

    in_tiers = manifest[manifest["tier"].isin(tiers)]
    subset = select_owner_class(manifest, owner_class, tiers)
    excluded = in_tiers.loc[~in_tiers.index.isin(subset.index), "owner_class"]

    image_files = {p.stem: p for p in (src_dir / "images").iterdir()}
    kept_boxes: Counter = Counter()
    removed_boxes: Counter = Counter()
    split_images: Dict[str, List[Path]] = {name: [] for name in SPLIT_NAMES}
    for image_id, split in zip(subset["image_id"], subset["split"]):
        src_img = image_files[image_id]
        dst_img = out_dir / "images" / src_img.name
        _link_or_copy(src_img, dst_img)
        rows = read_yolo_labels(src_dir / "labels" / f"{image_id}.txt")
        kept, removed = remap_rows(rows, id_map)
        (out_dir / "labels" / f"{image_id}.txt").write_text(
            format_yolo_rows(kept), encoding="utf-8"
        )
        kept_boxes.update(class_names[r[0]] for r in kept)
        removed_boxes.update(CLASS_NAMES[c] for c in removed)
        split_images[split].append(dst_img)

    write_split_lists(out_dir / "splits", split_images)
    write_dataset_yaml(
        out_dir / "dataset.yaml",
        out_dir,
        {name: f"splits/{name}.txt" for name in SPLIT_NAMES},
        class_names,
    )
    subset.to_csv(out_dir / "manifest_splits.csv", index=False)
    stats = SubsetStats(
        images=subset["tier"].value_counts().to_dict(),
        excluded_owner_classes=excluded.replace("", "none").value_counts().to_dict(),
        kept_boxes=dict(kept_boxes),
        removed_boxes=dict(removed_boxes),
    )
    return subset, stats
