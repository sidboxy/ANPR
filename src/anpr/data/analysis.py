"""Exploratory data analysis of the ANPR detection dataset.

Every function is a pure computation over the manifest and/or the per-object table and returns
a DataFrame (or dict), so the same numbers feed the markdown report, the plots and the tests.

Terminology:

* *manifest* - one row per image (``manifest_splits.csv`` / ``manifest_reviewed.csv``).
* *objects* - one row per labelled box, built by :func:`load_objects`.
* *owner* - the vehicle box that contains the annotated plate.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml

from anpr.classes import CLASS_NAMES
from anpr.data.review import build_review_groups, find_plate_owner_index
from anpr.data.yolo_io import read_yolo_labels

#: Detector training resolution used to express box sizes "as the network sees them".
TRAIN_IMGSZ = 640
#: COCO size buckets (box area in px^2 at network input).
COCO_SMALL, COCO_MEDIUM = 32**2, 96**2
#: Heuristic: below this native width (~8 px per character for 10 characters) OCR degrades.
OCR_MIN_PLATE_WIDTH = 80
#: Display order of tiers (auto-label tiers, then review outcomes).
TIER_ORDER = ("accept", "review", "reject", "dropped", "fix")


def load_manifest(data_dir: Path) -> pd.DataFrame:
    """Load the most processed manifest available (reviewed > split > raw)."""
    data_dir = Path(data_dir)
    for name in ("manifest_reviewed.csv", "manifest_splits.csv", "manifest.csv"):
        path = data_dir / name
        if path.exists():
            df = pd.read_csv(path, keep_default_na=False)
            for col in ("plate_valid", "plate_unreadable"):
                df[col] = df[col].astype(str).str.lower() == "true"
            if "split" not in df:
                df["split"] = "unsplit"
            df.attrs["source_file"] = name
            return df
    raise FileNotFoundError(f"No manifest found in {data_dir}")


def load_class_names(data_dir: Path) -> Tuple[str, ...]:
    """Class names from ``dataset.yaml`` (subsets re-index classes), else the unified taxonomy."""
    path = Path(data_dir) / "dataset.yaml"
    if path.exists():
        names = yaml.safe_load(path.read_text(encoding="utf-8")).get("names")
        if isinstance(names, dict):
            return tuple(names[k] for k in sorted(names))
        if isinstance(names, list):
            return tuple(names)
    return CLASS_NAMES


def load_objects(
    data_dir: Path,
    manifest: pd.DataFrame,
    labels_subdir: str = "labels",
    class_names: Sequence[str] = CLASS_NAMES,
):
    """Build the per-object table from YOLO label files.

    Args:
        data_dir: Dataset directory.
        manifest: Image manifest.
        labels_subdir: Label directory name inside ``data_dir``.
        class_names: Class id -> name mapping of the label files.

    Returns:
        DataFrame with one row per box: image metadata, class, normalised geometry, pixel size
        at native resolution and at :data:`TRAIN_IMGSZ`, COCO size bucket and owner flag.
    """
    labels_dir = Path(data_dir) / labels_subdir
    plate_id = list(class_names).index("plate")
    records = []
    for img in manifest.itertuples(index=False):
        path = labels_dir / f"{img.image_id}.txt"
        if not path.exists():
            continue
        rows = read_yolo_labels(path)
        owner = find_plate_owner_index(rows, plate_id=plate_id)
        scale = TRAIN_IMGSZ / max(img.width, img.height)
        for idx, (cls, cx, cy, w, h) in enumerate(rows):
            w_px, h_px = w * img.width, h * img.height
            area_640 = w_px * h_px * scale**2
            records.append(
                {
                    "image_id": img.image_id,
                    "source": img.source,
                    "split": img.split,
                    "tier": img.tier,
                    "class": class_names[cls],
                    "cx": cx,
                    "cy": cy,
                    "w": w,
                    "h": h,
                    "w_px": w_px,
                    "h_px": h_px,
                    "w_px_640": w_px * scale,
                    "h_px_640": h_px * scale,
                    "rel_area": w * h,
                    "aspect": w_px / h_px if h_px > 0 else np.nan,
                    "size_bucket": size_bucket(area_640),
                    "is_owner": idx == owner,
                }
            )
    return pd.DataFrame.from_records(records)


def size_bucket(area_px: float) -> str:
    """Return the COCO size bucket (``small``/``medium``/``large``) of a box area in px^2."""
    if area_px < COCO_SMALL:
        return "small"
    return "medium" if area_px < COCO_MEDIUM else "large"


def _ordered(df: pd.DataFrame, axis_values, axis: int = 1) -> pd.DataFrame:
    present = [v for v in axis_values if v in (df.columns if axis else df.index)]
    rest = [v for v in (df.columns if axis else df.index) if v not in present]
    return df[present + rest] if axis else df.loc[present + rest]


def crosstab(df: pd.DataFrame, rows: str, cols: str, order_cols=TIER_ORDER) -> pd.DataFrame:
    """Count table of ``rows`` x ``cols`` with totals, tiers in canonical order."""
    table = pd.crosstab(df[rows], df[cols])
    table = _ordered(table, order_cols)
    table["total"] = table.sum(axis=1)
    table.loc["total"] = table.sum()
    return table


def class_table(objects: pd.DataFrame, by: str = "tier") -> pd.DataFrame:
    """Object counts per class (rows, canonical class order) x ``by`` (columns)."""
    table = crosstab(objects, "class", by)
    return _ordered(table, list(CLASS_NAMES) + ["total"], axis=0)


def images_with_class(objects: pd.DataFrame, by: str = "tier") -> pd.DataFrame:
    """Number of images containing at least one box of each class, per ``by`` value."""
    dedup = objects.drop_duplicates(["image_id", "class"])
    return class_table(dedup, by)


def owner_class_table(manifest: pd.DataFrame, by: str = "tier") -> pd.DataFrame:
    """Plate-owner vehicle class per ``by`` value (``none`` = plate not inside a vehicle)."""
    df = manifest.assign(owner_class=manifest["owner_class"].replace("", "none"))
    table = crosstab(df, "owner_class", by)
    return _ordered(table, [*CLASS_NAMES, "none", "total"], axis=0)


def reasons_table(manifest: pd.DataFrame) -> pd.DataFrame:
    """Review reasons (exploded; an image can have several) x plate-owner class."""
    df = manifest[manifest["reasons"] != ""].copy()
    df["reason"] = df["reasons"].str.split(";")
    df = df.explode("reason")
    df["owner_class"] = df["owner_class"].replace("", "none")
    table = pd.crosstab(df["reason"], df["owner_class"])
    table["total"] = table.sum(axis=1)
    return table.sort_values("total", ascending=False)


def box_stats(objects: pd.DataFrame) -> pd.DataFrame:
    """Per-class size statistics (median and 10th/90th percentiles)."""

    def q(s: pd.Series, p: float) -> float:
        return float(s.quantile(p)) if len(s) else np.nan

    rows = {}
    for cls, g in objects.groupby("class"):
        rows[cls] = {
            "count": len(g),
            "w_px_p50": q(g["w_px"], 0.5),
            "h_px_p50": q(g["h_px"], 0.5),
            "w_px_640_p10": q(g["w_px_640"], 0.1),
            "w_px_640_p50": q(g["w_px_640"], 0.5),
            "rel_area_p10": q(g["rel_area"], 0.1),
            "rel_area_p50": q(g["rel_area"], 0.5),
            "rel_area_p90": q(g["rel_area"], 0.9),
            "aspect_p50": q(g["aspect"], 0.5),
        }
    table = pd.DataFrame.from_dict(rows, orient="index")
    return _ordered(table, CLASS_NAMES, axis=0)


def size_bucket_table(objects: pd.DataFrame) -> pd.DataFrame:
    """Share of boxes per COCO size bucket at training resolution, per class (rows sum to 1)."""
    table = pd.crosstab(objects["class"], objects["size_bucket"], normalize="index")
    table = _ordered(table, ["small", "medium", "large"])
    return _ordered(table, CLASS_NAMES, axis=0)


def vehicles_per_image(objects: pd.DataFrame, manifest: pd.DataFrame) -> pd.Series:
    """Distribution of the number of vehicle boxes per image (index = count, value = images)."""
    vehicles = objects[objects["class"] != "plate"].groupby("image_id").size()
    counts = vehicles.reindex(manifest["image_id"], fill_value=0)
    return counts.clip(upper=5).value_counts().sort_index().rename(index={5: "5+"})


def resolution_table(manifest: pd.DataFrame) -> pd.DataFrame:
    """Image size statistics per source."""
    g = manifest.assign(megapixels=manifest["width"] * manifest["height"] / 1e6)
    return g.groupby("source").agg(
        images=("image_id", "size"),
        width_p50=("width", "median"),
        height_p50=("height", "median"),
        width_min=("width", "min"),
        width_max=("width", "max"),
        megapixels_p50=("megapixels", "median"),
    )


def plate_text_summary(manifest: pd.DataFrame) -> Dict[str, float]:
    """Headline statistics of the plate transcriptions (OCR ground truth)."""
    valid = manifest[manifest["plate_valid"]]
    per_plate = valid.groupby("plate_text").size()
    return {
        "images": len(manifest),
        "valid_format": int(manifest["plate_valid"].sum()),
        "valid_rate": float(manifest["plate_valid"].mean()),
        "unreadable_marked": int(manifest["plate_unreadable"].sum()),
        "unique_valid_plates": int(per_plate.size),
        "images_per_plate_mean": float(per_plate.mean()) if len(per_plate) else 0.0,
        "images_per_plate_max": int(per_plate.max()) if len(per_plate) else 0,
        "plates_seen_once": int((per_plate == 1).sum()),
        "text_length_p50": float(valid["plate_text"].str.len().median()),
    }


def images_per_plate(manifest: pd.DataFrame) -> pd.Series:
    """How many images show each distinct valid plate, bucketed (1, 2, 3-5, 6-10, 11+)."""
    counts = manifest[manifest["plate_valid"]].groupby("plate_text").size()
    buckets = pd.cut(counts, [0, 1, 2, 5, 10, np.inf], labels=["1", "2", "3-5", "6-10", "11+"])
    return buckets.value_counts().sort_index()


def state_distribution(manifest: pd.DataFrame, unique_plates: bool = True) -> pd.Series:
    """Number of plates per state code (distinct plates by default, to discount video frames)."""
    df = manifest[manifest["plate_state"] != ""]
    if unique_plates:
        df = df.drop_duplicates("plate_text")
    return df["plate_state"].value_counts()


def char_frequency(manifest: pd.DataFrame, unique_plates: bool = True) -> pd.Series:
    """Character frequency over valid plate strings (OCR class balance), digits then letters."""
    df = manifest[manifest["plate_valid"]]
    if unique_plates:
        df = df.drop_duplicates("plate_text")
    counts = Counter("".join(df["plate_text"]))
    order = sorted(counts, key=lambda c: (not c.isdigit(), c))
    return pd.Series({c: counts[c] for c in order}, dtype=int)


def invalid_plate_examples(manifest: pd.DataFrame, n: int = 30) -> pd.DataFrame:
    """Most frequent transcriptions that fail format validation (label-noise audit)."""
    bad = manifest[~manifest["plate_valid"]]
    return (
        bad.groupby("plate_text_raw")
        .agg(images=("image_id", "size"), source=("source", "first"))
        .sort_values("images", ascending=False)
        .head(n)
    )


def owner_score_summary(manifest: pd.DataFrame) -> pd.DataFrame:
    """Fused plate-owner confidence per tier (images without an owner excluded)."""
    df = manifest[manifest["owner_class"] != ""]
    table = df.groupby("tier")["owner_score"].describe(percentiles=[0.1, 0.5, 0.9])
    return _ordered(table, TIER_ORDER, axis=0)


def split_balance(objects: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    """Images and objects per class for each split (training-balance check)."""
    table = class_table(objects[objects["split"].isin(["train", "val", "test"])], "split")
    table = _ordered(table, ["train", "val", "test", "total"])
    images = manifest["split"].value_counts()
    table.loc["images"] = [int(images.get(c, 0)) for c in table.columns[:-1]] + [
        int(images[images.index.isin(["train", "val", "test"])].sum())
    ]
    return table


def key_findings(manifest: pd.DataFrame, objects: pd.DataFrame) -> Dict[str, Optional[float]]:
    """Numbers quoted in the report's findings section."""
    plates = objects[objects["class"] == "plate"]
    return {
        "images": len(manifest),
        "accept_rate": float((manifest["tier"] == "accept").mean()),
        "plates_small_at_640": float((plates["size_bucket"] == "small").mean()),
        "plates_below_ocr_width": float((plates["w_px"] < OCR_MIN_PLATE_WIDTH).mean()),
        "plate_w_640_p50": float(plates["w_px_640"].median()) if len(plates) else None,
        "car_share_of_vehicles": float(
            (objects["class"] == "car").sum() / max((objects["class"] != "plate").sum(), 1)
        ),
    }


def review_backlog(manifest: pd.DataFrame) -> pd.DataFrame:
    """Vehicles (review groups) and frames still awaiting human review, per split.

    Groups are built exactly as in the review tool, so the numbers match what the reviewer
    will see. Rows are the suggested plate-owner class; columns ``<split>_vehicles`` and
    ``<split>_frames`` plus totals.
    """
    pending = manifest[manifest["tier"].isin(["review", "reject"])]
    groups = build_review_groups(manifest) if len(pending) else []
    records = [
        {
            "suggested_class": g.suggested_class or "none",
            "split": g.split,
            "frames": len(g.flagged_ids),
        }
        for g in groups
    ]
    columns = [f"{s}_{m}" for s in ("test", "val", "train") for m in ("vehicles", "frames")]
    if not records:
        return pd.DataFrame(columns=[*columns, "total_vehicles", "total_frames"])
    df = pd.DataFrame.from_records(records)
    vehicles = pd.crosstab(df["suggested_class"], df["split"])
    frames = pd.crosstab(df["suggested_class"], df["split"], values=df["frames"], aggfunc="sum")
    table = pd.DataFrame(index=vehicles.index)
    for split in ("test", "val", "train"):
        table[f"{split}_vehicles"] = vehicles.get(split, 0)
        table[f"{split}_frames"] = frames.get(split, 0)
    table = table.fillna(0).astype(int)
    table["total_vehicles"] = vehicles.sum(axis=1)
    table["total_frames"] = frames.fillna(0).sum(axis=1).astype(int)
    table.loc["total"] = table.sum()
    return _ordered(table, [*CLASS_NAMES, "none", "total"], axis=0)
