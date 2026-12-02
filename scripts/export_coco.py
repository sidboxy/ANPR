"""Export the YOLO dataset to the COCO layout used by RF-DETR and by the shared evaluation.

Example:
    python scripts/export_coco.py --data data/processed/np1_car_clean \
        --out data/processed/np1_car_coco

Output: <out>/{train,valid,test}/ with hard-linked images and _annotations.coco.json.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from anpr.data import analysis as eda
from anpr.data.coco_export import export_rfdetr_dataset
from anpr.data.split import SPLIT_NAMES


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--data",
        type=Path,
        default=Path("data/processed/np1_car_clean"),
        help="YOLO-format dataset with splits/ (source).",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path("data/processed/np1_car_coco"),
        help="Output folder in RF-DETR's COCO layout (train/, valid/, test/).",
    )
    return p.parse_args()


def main() -> None:  # noqa: D103 - CLI entry point documented in the module docstring
    args = parse_args()
    class_names = eda.load_class_names(args.data)
    counts = export_rfdetr_dataset(
        {s: args.data / "splits" / f"{s}.txt" for s in SPLIT_NAMES}, class_names, args.out
    )
    print(f"COCO export -> {args.out}: {counts}  classes={list(class_names)}")


if __name__ == "__main__":
    main()
