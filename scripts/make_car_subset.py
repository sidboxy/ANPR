"""Build the car-only dataset (cars + their plates) from the reviewed master dataset.

Re-run after every review session: decisions applied to the master (e.g. an SUV re-labelled
from truck to car) flow into the subset automatically.

Example:
    python scripts/make_car_subset.py --src data/processed/np1 --out data/processed/np1_car

Outputs (in --out):
    images/ labels/            car = 0, plate = 1; other vehicle boxes removed
    splits/*.txt dataset.yaml  same grouped split as the master
    manifest_splits.csv        one row per image (tier review = awaiting human review)
    subset_summary.json        what was kept/removed + review backlog
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from anpr.data import analysis as eda
from anpr.data.subset import CAR_SUBSET_CLASSES, build_class_subset


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--src",
        type=Path,
        default=Path("data/processed/np1"),
        help="Reviewed master dataset (all vehicle classes).",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path("data/processed/np1_car"),
        help="Output folder for the car + plate dataset.",
    )
    p.add_argument(
        "--tiers",
        nargs="+",
        default=["accept", "review"],
        help="Tiers to include; use 'accept' alone to leave unreviewed frames out.",
    )
    return p.parse_args()


def main() -> None:  # noqa: D103 - CLI entry point documented in the module docstring
    args = parse_args()
    master = eda.load_manifest(args.src)
    subset, stats = build_class_subset(
        args.src, args.out, master, CAR_SUBSET_CLASSES, "car", args.tiers
    )
    reviewed = master["reviewed"] if "reviewed" in master else pd.Series(dtype=str)
    summary = {
        "master_manifest": master.attrs["source_file"],
        "reviewed_frames": int(reviewed.astype(str).str.lower().eq("true").sum()),
        **asdict(stats),
        "car_backlog": eda.review_backlog(subset).to_dict(orient="index"),
        "master_backlog": eda.review_backlog(master).to_dict(orient="index"),
    }
    (args.out / "subset_summary.json").write_text(json.dumps(summary, indent=2), "utf-8")

    print(f"Car subset -> {args.out}  ({len(subset)} images)")
    print("  images per tier:      ", stats.images)
    print("  per split:            ", subset["split"].value_counts().to_dict())
    print("  boxes kept:           ", stats.kept_boxes)
    print("  boxes removed:        ", stats.removed_boxes)
    print("  images left out (owner class):", stats.excluded_owner_classes)
    print("\nCar review backlog (vehicles / frames):")
    print(eda.review_backlog(subset).to_string())


if __name__ == "__main__":
    main()
