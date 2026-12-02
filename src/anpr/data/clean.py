"""Remove small secondary vehicles so each image is about its main (plate-owning) vehicle.

Auto-labelling also boxes background vehicles: cars parked behind or beside the main car,
often cut off by the image border. Measured on the car subset, 898 of 958 secondary car boxes
are smaller than a third of the main car. Most of them are *real* cars, so simply deleting
their labels would teach the detector that visible cars are background. Instead:

* **mask** (default): delete the label and paint the box with neutral grey (YOLO letterbox
  grey 114), except where it overlaps the main vehicle or the plate. No unlabelled car pixels
  remain. A small box lying mostly *inside* the main vehicle's box cannot be painted without
  damaging the main vehicle, so its label is kept.
* **drop**: delete the label only (fast, but leaves unlabelled cars in the image).
* **keep**: change nothing (baseline for comparison).

Secondary boxes at least ``min_area_ratio`` of the main box are always kept.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

import numpy as np

from anpr.data.review import find_plate_owner_index
from anpr.data.yolo_io import YoloRow, yolo_to_xyxy
from anpr.geometry import Box, box_area, intersection_area, iou

MODES: Tuple[str, ...] = ("mask", "drop", "keep")


@dataclass(frozen=True)
class CleanConfig:
    """Cleaning thresholds.

    Attributes:
        min_area_ratio: Secondary boxes smaller than this fraction of the main box are cleaned.
        max_inside_for_mask: In ``mask`` mode, a small box with more than this fraction of its
            area inside the main box keeps its label instead of being painted.
        mode: One of :data:`MODES`.
        fill: BGR colour used for painting.
        dup_iou: A secondary vehicle box overlapping the main box (or another kept vehicle box)
            with at least this IoU is a duplicate of the same vehicle and is removed, unpainted.
    """

    min_area_ratio: float = 1 / 3
    max_inside_for_mask: float = 0.5
    mode: str = "mask"
    fill: Tuple[int, int, int] = (114, 114, 114)
    dup_iou: float = 0.7

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"Unknown mode {self.mode!r}; expected one of {MODES}")


@dataclass
class CleanPlan:
    """What to do with one image's labels.

    Attributes:
        rows: Label rows to write.
        mask_boxes: Normalised boxes to paint over.
        protect_boxes: Normalised boxes never painted (main vehicle and plates).
        removed: Number of small boxes removed (painted in ``mask`` mode).
        kept_inside: Number of small boxes kept because they lie inside the main box.
        duplicates: Number of duplicate boxes of an already-kept vehicle removed.
    """

    rows: List[YoloRow]
    mask_boxes: List[Box] = field(default_factory=list)
    protect_boxes: List[Box] = field(default_factory=list)
    removed: int = 0
    kept_inside: int = 0
    duplicates: int = 0


def plan_cleaning(
    rows: Sequence[YoloRow], plate_id: int, config: CleanConfig = CleanConfig()
) -> CleanPlan:
    """Decide which secondary vehicle boxes to remove/paint in one label file.

    Duplicates of a kept vehicle (IoU >= ``dup_iou``) are removed first; then small secondary
    boxes are removed/painted. Images without a main vehicle (no box contains the plate) are
    left unchanged.
    """
    rows = list(rows)
    owner = find_plate_owner_index(rows, plate_id=plate_id)
    if config.mode == "keep" or owner is None:
        return CleanPlan(rows=rows)
    main = yolo_to_xyxy(rows[owner])
    main_area = box_area(main)
    plan = CleanPlan(
        rows=[], protect_boxes=[main] + [yolo_to_xyxy(r) for r in rows if r[0] == plate_id]
    )
    kept_vehicles = [main]
    for idx, row in enumerate(rows):
        box = yolo_to_xyxy(row)
        area = box_area(box)
        secondary = idx != owner and row[0] != plate_id
        if secondary and any(iou(box, k) >= config.dup_iou for k in kept_vehicles):
            plan.duplicates += 1
            continue
        small = secondary and area < config.min_area_ratio * main_area
        if not small:
            plan.rows.append(row)
            if secondary:
                kept_vehicles.append(box)
            continue
        inside = intersection_area(box, main) / area if area > 0 else 0.0
        if config.mode == "mask" and inside > config.max_inside_for_mask:
            plan.rows.append(row)
            plan.kept_inside += 1
            continue
        plan.removed += 1
        if config.mode == "mask":
            plan.mask_boxes.append(box)
    return plan


def _to_pixels(box: Box, width: int, height: int) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    return (
        max(0, int(np.floor(x1 * width))),
        max(0, int(np.floor(y1 * height))),
        min(width, int(np.ceil(x2 * width))),
        min(height, int(np.ceil(y2 * height))),
    )


def apply_mask(
    image: np.ndarray,
    mask_boxes: Sequence[Box],
    protect_boxes: Sequence[Box],
    fill: Tuple[int, int, int] = (114, 114, 114),
) -> np.ndarray:
    """Return a copy of ``image`` with ``mask_boxes`` painted, except inside ``protect_boxes``."""
    height, width = image.shape[:2]
    paint = np.zeros((height, width), dtype=bool)
    for box in mask_boxes:
        x1, y1, x2, y2 = _to_pixels(box, width, height)
        paint[y1:y2, x1:x2] = True
    for box in protect_boxes:
        x1, y1, x2, y2 = _to_pixels(box, width, height)
        paint[y1:y2, x1:x2] = False
    out = image.copy()
    out[paint] = fill
    return out
