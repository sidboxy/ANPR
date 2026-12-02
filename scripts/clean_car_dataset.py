"""Clean the car dataset: remove small background cars so each image is about its main car.

Default (``--mode mask``): secondary car boxes smaller than ``--min-area-ratio`` of the main
(plate-owning) car are removed from the labels *and* painted grey in the image, so no unlabelled
car is left behind. See :mod:`anpr.data.clean` for the rules.

The source dataset is never modified: painted images are written as new files, unchanged images
are hard-linked.

Example:
    python scripts/clean_car_dataset.py
    python scripts/analyze_dataset.py --data data/processed/np1_car_clean
        --out reports/data_analysis_car_clean --title "NP_1 car-only, cleaned"

Outputs (in --out):
    images/ labels/ splits/ dataset.yaml manifest_splits.csv   ready for training
    clean_summary.json                                          what was changed
    preview/before_after_*.jpg                                  visual check of changed images
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

from anpr.data import analysis as eda
from anpr.data.autolabel_pipeline import read_image
from anpr.data.clean import MODES, CleanConfig, apply_mask, plan_cleaning
from anpr.data.split import SPLIT_NAMES
from anpr.data.yolo_io import (
    YoloRow,
    format_yolo_rows,
    read_yolo_labels,
    write_dataset_yaml,
    write_split_lists,
    yolo_to_xyxy,
)
from anpr.utils.viz import make_contact_sheet

PREVIEW_COLORS = {"car": (224, 125, 37), "plate": (23, 138, 0)}  # BGR, report palette
MASK_COLOR = (61, 60, 220)  # red outline: what gets removed


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--src",
        type=Path,
        default=Path("data/processed/np1_car"),
        help="Car-only dataset to clean (never modified).",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path("data/processed/np1_car_clean"),
        help="Output folder for the cleaned dataset.",
    )
    p.add_argument(
        "--mode",
        choices=MODES,
        default="mask",
        help="mask: remove + paint grey; drop: remove label only; keep: no change.",
    )
    p.add_argument(
        "--min-area-ratio",
        type=float,
        default=1 / 3,
        help="Secondary cars smaller than this fraction of the main car are cleaned.",
    )
    p.add_argument(
        "--max-inside-for-mask",
        type=float,
        default=0.5,
        help="Mask mode: keep small boxes with more than this share inside the main car.",
    )
    p.add_argument(
        "--dup-iou", type=float, default=0.7, help="IoU at which a box duplicates a kept vehicle."
    )
    p.add_argument(
        "--remove-inside",
        action="store_true",
        help="Also remove small boxes lying inside the main car's box (only the part outside "
        "the main box can be painted).",
    )
    p.add_argument("--preview", type=int, default=24, help="Changed images to preview (0=off).")
    p.add_argument("--seed", type=int, default=0, help="Random seed for choosing preview images.")
    return p.parse_args()


def write_image(path: Path, image: np.ndarray) -> None:
    """Write an image to a (possibly non-ASCII) path, keeping the file extension."""
    ext = path.suffix.lower() if path.suffix.lower() in (".jpg", ".jpeg", ".png") else ".jpg"
    ok, buf = cv2.imencode(ext, image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise OSError(f"Could not encode {path}")
    buf.tofile(str(path))


def link_or_copy(src: Path, dst: Path) -> None:
    """Hard-link ``src`` to ``dst`` (no extra disk space), falling back to a copy."""
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def draw(image: np.ndarray, rows: List[YoloRow], class_names, masked=()) -> np.ndarray:
    """Draw label boxes (and boxes that will be removed, in red) for the preview."""
    out = image.copy()
    h, w = out.shape[:2]
    thick = max(2, w // 300)
    for row in rows:
        x1, y1, x2, y2 = yolo_to_xyxy(row)
        color = PREVIEW_COLORS.get(class_names[row[0]], (200, 200, 200))
        cv2.rectangle(out, (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h)), color, thick)
    for x1, y1, x2, y2 in masked:
        cv2.rectangle(
            out, (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h)), MASK_COLOR, thick
        )
    return out


def main() -> None:  # noqa: D103 - CLI entry point documented in the module docstring
    args = parse_args()
    if args.src.resolve() == args.out.resolve():
        raise SystemExit("--out must differ from --src (the source dataset is never modified)")
    max_inside = 1.0 if args.remove_inside else args.max_inside_for_mask
    config = CleanConfig(args.min_area_ratio, max_inside, args.mode, dup_iou=args.dup_iou)
    class_names = eda.load_class_names(args.src)
    plate_id = list(class_names).index("plate")
    manifest = eda.load_manifest(args.src)

    for sub in ("images", "labels", "preview"):
        shutil.rmtree(args.out / sub, ignore_errors=True)
        (args.out / sub).mkdir(parents=True)

    image_files = {p.stem: p for p in (args.src / "images").iterdir()}
    split_images: Dict[str, List[Path]] = {name: [] for name in SPLIT_NAMES}
    removed, painted, kept_inside, duplicates, changed = [], [], [], [], []
    for image_id, split in zip(manifest["image_id"], manifest["split"]):
        src_img = image_files[image_id]
        dst_img = args.out / "images" / src_img.name
        rows = read_yolo_labels(args.src / "labels" / f"{image_id}.txt")
        plan = plan_cleaning(rows, plate_id, config)
        if plan.mask_boxes:
            image = read_image(src_img)
            write_image(
                dst_img, apply_mask(image, plan.mask_boxes, plan.protect_boxes, config.fill)
            )
        else:
            link_or_copy(src_img, dst_img)
        (args.out / "labels" / f"{image_id}.txt").write_text(
            format_yolo_rows(plan.rows), encoding="utf-8"
        )
        removed.append(plan.removed)
        painted.append(len(plan.mask_boxes))
        kept_inside.append(plan.kept_inside)
        duplicates.append(plan.duplicates)
        if plan.removed or plan.duplicates:
            changed.append((image_id, src_img, dst_img, rows, plan))
        if split in split_images:
            split_images[split].append(dst_img)

    manifest = manifest.assign(
        clean_removed=removed,
        clean_painted=painted,
        clean_kept_inside=kept_inside,
        clean_duplicates=duplicates,
    )
    manifest.to_csv(args.out / "manifest_splits.csv", index=False)
    write_split_lists(args.out / "splits", split_images)
    write_dataset_yaml(
        args.out / "dataset.yaml",
        args.out,
        {name: f"splits/{name}.txt" for name in SPLIT_NAMES},
        class_names,
    )

    # ---- preview: before (red = removed) | after --------------------------------------------
    random.Random(args.seed).shuffle(changed)
    per_sheet = 6
    for sheet_idx in range(0, min(args.preview, len(changed)), per_sheet):
        tiles = []
        for _, src_img, dst_img, rows, plan in changed[sheet_idx : sheet_idx + per_sheet]:
            removed_boxes = [yolo_to_xyxy(r) for r in rows if r not in plan.rows]
            tiles.append(draw(read_image(src_img), rows, class_names, removed_boxes))
            tiles.append(draw(read_image(dst_img), plan.rows, class_names))
        sheet = make_contact_sheet(
            tiles,
            [
                f"before (red = removed) | after   mode={args.mode}  "
                f"ratio<{args.min_area_ratio:.2f}"
            ],
            [],
            cols=2,
        )
        write_image(args.out / "preview" / f"before_after_{sheet_idx // per_sheet:02d}.jpg", sheet)

    if (args.src / "subset_summary.json").exists():  # keep provenance for the report
        shutil.copyfile(args.src / "subset_summary.json", args.out / "subset_summary.json")
    summary = {
        "source": str(args.src),
        "config": {**config.__dict__, "fill": list(config.fill)},
        "images": len(manifest),
        "images_changed": int((manifest["clean_removed"] > 0).sum()),
        "boxes_removed": int(manifest["clean_removed"].sum()),
        "boxes_painted": int(manifest["clean_painted"].sum()),
        "small_boxes_kept_inside_main": int(manifest["clean_kept_inside"].sum()),
        "duplicate_boxes_removed": int(manifest["clean_duplicates"].sum()),
        "images_with_duplicates": int((manifest["clean_duplicates"] > 0).sum()),
        "images_changed_per_split": manifest[manifest["clean_removed"] > 0]["split"]
        .value_counts()
        .to_dict(),
    }
    (args.out / "clean_summary.json").write_text(json.dumps(summary, indent=2), "utf-8")
    print(json.dumps(summary, indent=2))
    print(f"\nPreview sheets: {args.out / 'preview'}")


if __name__ == "__main__":
    main()
