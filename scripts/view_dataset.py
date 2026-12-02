"""Browse a dataset with its labels drawn, in a window or as exported overlay images.

Box colours: green = main car (owns the plate), blue = other car, red = small car kept
(smaller than ``--min-area-ratio`` of the main car), amber = plate.

Filters (``--show``):
    all       every image
    small     images that still contain small secondary cars (the "kept inside" boxes)
    changed   images the cleaning step changed (small boxes painted or duplicates removed)
    review    images still awaiting human review (tier = review)

Keys (window mode): n / RIGHT / SPACE next page, p / LEFT previous page, q / ESC quit.

Examples:
    python scripts/view_dataset.py --show small
    python scripts/view_dataset.py --show all --split test
    python scripts/view_dataset.py --show small --export reports/viewer
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import cv2
import numpy as np
import pandas as pd

from anpr.data import analysis as eda
from anpr.data.autolabel_pipeline import read_image
from anpr.data.review import find_plate_owner_index
from anpr.data.yolo_io import YoloRow, read_yolo_labels, yolo_to_xyxy
from anpr.geometry import box_area
from anpr.utils.viz import make_contact_sheet

WINDOW = "ANPR dataset viewer"
GREEN, BLUE, RED, AMBER = (0, 170, 0), (224, 125, 37), (61, 60, 220), (0, 165, 255)
LEFT_KEYS = {2424832, 65361}
RIGHT_KEYS = {2555904, 65363}
FILTERS = ("all", "small", "changed", "review")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--data",
        type=Path,
        default=Path("data/processed/np1_car_clean"),
        help="Dataset folder to browse.",
    )
    p.add_argument(
        "--show",
        choices=FILTERS,
        default="all",
        help="Which images to show (see the filters above).",
    )
    p.add_argument(
        "--split",
        choices=("train", "val", "test"),
        default=None,
        help="Only this split (default: all).",
    )
    p.add_argument(
        "--min-area-ratio",
        type=float,
        default=1 / 3,
        help="Secondary cars below this fraction of the main car are drawn red.",
    )
    p.add_argument("--per-page", type=int, default=6, help="Images per page.")
    p.add_argument("--export", type=Path, default=None, help="Write overlays here, no window.")
    return p.parse_args()


def small_box_indices(rows: List[YoloRow], plate_id: int, ratio: float) -> List[int]:
    """Indices of secondary vehicle boxes smaller than ``ratio`` x the main vehicle box."""
    owner = find_plate_owner_index(rows, plate_id=plate_id)
    if owner is None:
        return []
    main_area = box_area(yolo_to_xyxy(rows[owner]))
    return [
        i
        for i, r in enumerate(rows)
        if i != owner and r[0] != plate_id and box_area(yolo_to_xyxy(r)) < ratio * main_area
    ]


def render(image: np.ndarray, rows: List[YoloRow], plate_id: int, ratio: float, caption: str):
    """Draw boxes and a caption on a copy of ``image``."""
    out = image.copy()
    h, w = out.shape[:2]
    thick = max(2, round(max(h, w) / 250))
    owner = find_plate_owner_index(rows, plate_id=plate_id)
    small = set(small_box_indices(rows, plate_id, ratio))
    for i, row in enumerate(rows):
        if row[0] == plate_id:
            color = AMBER
        elif i == owner:
            color = GREEN
        else:
            color = RED if i in small else BLUE
        x1, y1, x2, y2 = yolo_to_xyxy(row)
        cv2.rectangle(out, (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h)), color, thick)
    scale = max(0.5, max(h, w) / 900)
    (tw, th), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    cv2.rectangle(out, (0, 0), (tw + 10, th + 12), (25, 25, 25), -1)
    cv2.putText(
        out, caption, (5, th + 6), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA
    )
    return out


def select(manifest: pd.DataFrame, labels: dict, show: str, plate_id: int, ratio: float):
    """Filter the manifest according to ``--show``."""
    if show == "small":
        keep = [bool(small_box_indices(labels[i], plate_id, ratio)) for i in manifest["image_id"]]
        return manifest[keep]
    if show == "changed":
        if "clean_removed" not in manifest:
            raise SystemExit("--show changed needs a cleaned dataset (clean_removed column)")
        changed = manifest["clean_removed"].astype(int) > 0
        if "clean_duplicates" in manifest:
            changed |= manifest["clean_duplicates"].astype(int) > 0
        return manifest[changed]
    if show == "review":
        return manifest[manifest["tier"] == "review"]
    return manifest


def main() -> None:  # noqa: D103 - CLI entry point documented in the module docstring
    args = parse_args()
    class_names = eda.load_class_names(args.data)
    plate_id = list(class_names).index("plate")
    manifest = eda.load_manifest(args.data)
    if args.split:
        manifest = manifest[manifest["split"] == args.split]
    labels = {i: read_yolo_labels(args.data / "labels" / f"{i}.txt") for i in manifest["image_id"]}
    selected = select(manifest, labels, args.show, plate_id, args.min_area_ratio)
    image_files = {p.stem: p for p in (args.data / "images").iterdir()}
    split_note = f" --split {args.split}" if args.split else ""
    print(f"{len(selected)} images match --show {args.show}{split_note}")

    def tile(image_id: str, split: str, tier: str) -> np.ndarray:
        rows = labels[image_id]
        n_small = len(small_box_indices(rows, plate_id, args.min_area_ratio))
        caption = f"{split} {tier} small={n_small}"
        return render(
            read_image(image_files[image_id]), rows, plate_id, args.min_area_ratio, caption
        )

    items = list(zip(selected["image_id"], selected["split"], selected["tier"]))
    if args.export:
        out_dir = args.export / args.show
        for image_id, split, tier in items:
            (out_dir / split).mkdir(parents=True, exist_ok=True)
            ok, buf = cv2.imencode(".jpg", tile(image_id, split, tier))
            buf.tofile(str(out_dir / split / f"{image_id}.jpg"))
        print(f"Exported {len(items)} overlays to {out_dir}")
        return

    pages = max(1, -(-len(items) // args.per_page))
    page = 0
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    while True:
        chunk = items[page * args.per_page : (page + 1) * args.per_page]
        sheet = make_contact_sheet(
            [tile(*it) for it in chunk],
            [
                f"page {page + 1}/{pages}   {len(items)} images   show={args.show}",
                "green main car | blue other car | red small car | amber plate",
            ],
            ["n/RIGHT/SPACE next   p/LEFT previous   q/ESC quit"],
        )
        print(f"page {page + 1}:", ", ".join(it[0] for it in chunk))
        cv2.imshow(WINDOW, sheet)
        key = cv2.waitKeyEx(0)
        if key in (27, ord("q"), -1) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key in RIGHT_KEYS or key in (ord("n"), 32):
            page = min(pages - 1, page + 1)
        elif key in LEFT_KEYS or key == ord("p"):
            page = max(0, page - 1)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
