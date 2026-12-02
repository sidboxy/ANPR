"""Create leakage-free train/val/test splits from an auto-label manifest.

Images are grouped by plate number (video frames and repeat listings of one vehicle stay in
the same split) and stratified by source folder.

Example:
    python scripts/make_splits.py --data data/processed/np1 --tiers accept review
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from anpr.classes import CLASS_NAMES
from anpr.data.split import SPLIT_NAMES, SplitItem, grouped_split, vehicle_group_key
from anpr.data.yolo_io import write_dataset_yaml, write_split_lists


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--data",
        type=Path,
        default=Path("data/processed/np1"),
        help="Directory with manifest.csv, images/ and labels/.",
    )
    p.add_argument(
        "--tiers",
        nargs="+",
        default=["accept", "review"],
        choices=["accept", "review", "reject"],
        help="Tiers to include.",
    )
    p.add_argument(
        "--ratios",
        nargs=3,
        type=float,
        default=[0.7, 0.15, 0.15],
        metavar=("TRAIN", "VAL", "TEST"),
        help="Train / val / test fractions.",
    )
    p.add_argument("--seed", type=int, default=42, help="Random seed of the grouped split.")
    return p.parse_args()


def main() -> None:
    """Build split list files and an Ultralytics dataset YAML."""
    args = parse_args()
    manifest = pd.read_csv(args.data / "manifest.csv", keep_default_na=False)
    manifest["plate_valid"] = manifest["plate_valid"].astype(str).str.lower() == "true"
    subset = manifest[manifest["tier"].isin(args.tiers)].copy()

    subset["group"] = [
        vehicle_group_key(t, v, i)
        for t, v, i in zip(subset["plate_text"], subset["plate_valid"], subset["image_id"])
    ]
    items = [SplitItem(i, g, s) for i, g, s in zip(subset.image_id, subset.group, subset.source)]
    assignment = grouped_split(items, tuple(args.ratios), seed=args.seed)
    subset["split"] = subset["image_id"].map(assignment)

    image_files = {p.stem: p for p in (args.data / "images").iterdir()}
    write_split_lists(
        args.data / "splits",
        {
            name: [image_files[i] for i in subset.loc[subset["split"] == name, "image_id"]]
            for name in SPLIT_NAMES
        },
    )

    write_dataset_yaml(
        args.data / "dataset.yaml",
        args.data,
        {n: f"splits/{n}.txt" for n in SPLIT_NAMES},
        CLASS_NAMES,
    )
    manifest = manifest.merge(subset[["image_id", "split"]], on="image_id", how="left")
    manifest["split"] = manifest["split"].fillna("excluded")
    manifest.to_csv(args.data / "manifest_splits.csv", index=False)

    print(pd.crosstab(manifest["source"], manifest["split"], margins=True))
    leaks = subset.groupby("group")["split"].nunique().gt(1).sum()
    print(f"\nGroups spanning more than one split: {leaks}")


if __name__ == "__main__":
    main()
