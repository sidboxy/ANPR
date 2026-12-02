"""Build the OCR plate-crop dataset from NP_1 (Indian) and CarLongPlate (Vietnamese).

* NP_1: every readable plate of the master manifest. The VOC object name is the human
  transcription; the split is the detector's grouped split, so a plate tested in detection is
  also tested in OCR.
* CarLongPlate: every ``CarLongPlate*`` image of the Roboflow archive, all three archive
  splits (that split is image-level and ignored). The CSV gives only boxes, so the text is
  pending until ``pseudo_label_plates.py`` and the review; the split is assigned afterwards.

Example:
    python scripts/build_plate_crops.py  # defaults: data/raw/NP_1, data/raw/archive_carlong

Outputs (in --out):
    crops/np1/*.jpg crops/carlong/*.jpg   context crops (plate + 25% margin)
    manifest_crops.csv                    one row per plate, columns ``MANIFEST_COLUMNS``
"""

from __future__ import annotations

import argparse
import ast
import csv
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import cv2
import pandas as pd
from tqdm import tqdm

from anpr.data.plate_text import normalize_plate
from anpr.geometry import Box
from anpr.recognition.crops import MANIFEST_COLUMNS, extract_context_crop, read_roboflow_csv

ARCHIVE_SPLITS: Tuple[str, ...] = ("train", "valid", "test")
CARLONG_PREFIX = "CarLongPlate"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--np1-root", type=Path, default=Path("data/raw/NP_1"), help="NP_1 (read-only)")
    p.add_argument(
        "--np1-manifest",
        type=Path,
        default=Path("data/processed/np1/manifest_splits.csv"),
        help="NP_1 master manifest with the detector's grouped split.",
    )
    p.add_argument(
        "--archive",
        type=Path,
        default=Path("data/raw/archive_carlong"),
        help="Roboflow plate archive (only CarLongPlate* images are used)",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path("data/processed/ocr"),
        help="Output folder for crops/ and manifest_crops.csv.",
    )
    p.add_argument("--quality", type=int, default=95, help="JPEG quality of stored crops")
    return p.parse_args()


def np1_plates(manifest: Path, root: Path) -> Iterator[Tuple[Path, Box, str, str, str]]:
    """Yield ``(image, box, text, split, image_id)`` for every usable NP_1 plate."""
    m = pd.read_csv(manifest)
    keep = (m["split"] != "excluded") & ~m["plate_unreadable"].astype(bool)
    for row in m[keep].itertuples(index=False):
        box = tuple(float(v) for v in ast.literal_eval(row.plate_box))
        yield root / row.src_path, box, normalize_plate(row.plate_text), row.split, row.image_id


def carlong_plates(archive: Path) -> Iterator[Tuple[Path, Box, str]]:
    """Yield ``(image, box, image_name)`` for every CarLongPlate box of the archive."""
    for split in ARCHIVE_SPLITS:
        folder = archive / split / split
        for name, boxes in sorted(read_roboflow_csv(folder / "_annotations.csv").items()):
            if name.startswith(CARLONG_PREFIX):
                for box in boxes:
                    yield folder / name, box, f"{split}/{name}"


def main() -> None:  # noqa: D103 - CLI entry point documented in the module docstring
    args = parse_args()
    rows: List[Dict[str, object]] = []
    failed: List[str] = []

    def add(source: str, region: str, image_path: Path, box: Box, **fields) -> None:
        image = cv2.imread(str(image_path))
        if image is None:
            failed.append(f"{source}: unreadable image {image_path}")
            return
        try:
            crop = extract_context_crop(image, box)
        except ValueError as exc:
            failed.append(f"{source}: {exc}")
            return
        crop_id = f"{source}_{len(rows):05d}"
        rel = Path("crops") / source / f"{crop_id}.jpg"
        (args.out / rel.parent).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.out / rel), crop.image, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
        x1, y1, x2, y2 = crop.box
        rows.append(
            {
                "crop_id": crop_id,
                "source": source,
                "region": region,
                "crop_path": rel.as_posix(),
                "box_x1": round(x1, 2),
                "box_y1": round(y1, 2),
                "box_x2": round(x2, 2),
                "box_y2": round(y2, 2),
                "plate_w": round(box[2] - box[0], 1),
                "plate_h": round(box[3] - box[1], 1),
                **fields,
            }
        )

    for path, box, text, split, image_id in tqdm(
        list(np1_plates(args.np1_manifest, args.np1_root)), desc="NP_1"
    ):
        add(
            "np1",
            "IN",
            path,
            box,
            src_image=image_id,
            text=text,
            label_source="human",
            split=split,
        )
    for path, box, name in tqdm(list(carlong_plates(args.archive)), desc="CarLongPlate"):
        add("carlong", "VN", path, box, src_image=name, text="", label_source="pending", split="")

    out = args.out / "manifest_crops.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    df = pd.DataFrame(rows)
    print(f"{len(df)} crops -> {out}")
    print(df.groupby(["source", "split"]).size().to_string())
    for msg in failed:
        print("skipped", msg)


if __name__ == "__main__":
    main()
