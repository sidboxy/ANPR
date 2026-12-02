"""Plate-crop extraction and the OCR crop manifest.

Every plate is stored once, as a *context crop*: the annotated box plus a margin on each side.
The manifest keeps the tight box in crop coordinates, so training can jitter the crop inside
the margin (imitating imperfect detector boxes) while evaluation uses one fixed crop.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from anpr.geometry import Box

#: Margin of a stored context crop, as a fraction of the plate width / height on each side.
CONTEXT_PAD: float = 0.25
#: Margin used to cut the evaluation crop from the context crop (detector boxes are tight).
EVAL_PAD: float = 0.05
#: Very large plates (close-ups) are downscaled so the plate is at most this wide.
MAX_PLATE_WIDTH: int = 400

#: Columns of ``manifest_crops.csv`` in order.
MANIFEST_COLUMNS: Tuple[str, ...] = (
    "crop_id",
    "source",
    "region",
    "src_image",
    "crop_path",
    "box_x1",
    "box_y1",
    "box_x2",
    "box_y2",
    "plate_w",
    "plate_h",
    "text",
    "label_source",
    "split",
)


@dataclass(frozen=True)
class PlateCrop:
    """A context crop and where the plate lies inside it.

    Attributes:
        image: BGR crop.
        box: Tight plate box in crop pixels.
        scale: Factor applied to the source pixels (``< 1`` if the crop was downscaled).
    """

    image: np.ndarray
    box: Box
    scale: float


def pad_box(box: Box, pad: float, width: int, height: int) -> Tuple[int, int, int, int]:
    """Grow ``box`` by ``pad`` x its size on each side and clip it to the image (integers).

    Example:
        >>> pad_box((100, 50, 200, 70), 0.1, 1000, 1000)
        (90, 48, 210, 72)
    """
    x1, y1, x2, y2 = box
    dx, dy = pad * (x2 - x1), pad * (y2 - y1)
    return (
        max(0, int(np.floor(x1 - dx))),
        max(0, int(np.floor(y1 - dy))),
        min(width, int(np.ceil(x2 + dx))),
        min(height, int(np.ceil(y2 + dy))),
    )


def extract_context_crop(
    image: np.ndarray,
    box: Box,
    pad: float = CONTEXT_PAD,
    max_plate_width: int = MAX_PLATE_WIDTH,
) -> PlateCrop:
    """Cut a plate with a context margin from ``image``.

    Args:
        image: Full BGR image.
        box: Plate box ``(x1, y1, x2, y2)`` in image pixels.
        pad: Margin on each side as a fraction of the plate size.
        max_plate_width: Downscale the crop if the plate is wider than this.

    Raises:
        ValueError: If the box is empty after clipping to the image.
    """
    import cv2

    h, w = image.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box)
    x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)
    if x2 - x1 < 1 or y2 - y1 < 1:
        raise ValueError(f"empty plate box {box} for image of size {w}x{h}")
    cx1, cy1, cx2, cy2 = pad_box((x1, y1, x2, y2), pad, w, h)
    crop = image[cy1:cy2, cx1:cx2]
    inner = (x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1)
    scale = min(1.0, max_plate_width / (x2 - x1))
    if scale < 1.0:
        size = (max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale)))
        crop = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
        inner = tuple(v * scale for v in inner)
    return PlateCrop(np.ascontiguousarray(crop), inner, scale)


def eval_crop(context: np.ndarray, box: Box, pad: float = EVAL_PAD) -> np.ndarray:
    """Cut the fixed evaluation crop (tight box + ``pad``) out of a context crop."""
    h, w = context.shape[:2]
    x1, y1, x2, y2 = pad_box(box, pad, w, h)
    return context[y1:y2, x1:x2]


def read_roboflow_csv(path: Path) -> Dict[str, List[Box]]:
    """Read a Roboflow ``_annotations.csv`` into ``filename -> [boxes]`` (blank rows skipped)."""
    boxes: Dict[str, List[Box]] = defaultdict(list)
    with Path(path).open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if not row.get("filename") or not row.get("xmin"):
                continue
            boxes[row["filename"]].append(
                tuple(float(row[k]) for k in ("xmin", "ymin", "xmax", "ymax"))
            )
    return dict(boxes)


def crop_box(row: dict) -> Box:
    """Return the tight plate box of a manifest row (crop pixels)."""
    return tuple(float(row[k]) for k in ("box_x1", "box_y1", "box_x2", "box_y2"))
