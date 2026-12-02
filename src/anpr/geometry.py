"""Bounding-box geometry and multi-model box fusion.

Boxes are ``(x1, y1, x2, y2)`` tuples in absolute pixel coordinates throughout the project.
Conversion to normalised YOLO format happens only at export time.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Sequence, Tuple

Box = Tuple[float, float, float, float]


def box_area(box: Box) -> float:
    """Return the area of a box (zero for degenerate boxes)."""
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def intersection_area(a: Box, b: Box) -> float:
    """Return the area of the overlap between two boxes."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    return box_area((x1, y1, x2, y2))


def iou(a: Box, b: Box) -> float:
    """Return the intersection-over-union of two boxes, in ``[0, 1]``."""
    inter = intersection_area(a, b)
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0 else 0.0


def containment(inner: Box, outer: Box) -> float:
    """Return the fraction of ``inner`` covered by ``outer``, in ``[0, 1]``.

    Used to decide which vehicle a plate belongs to: a plate fully inside a vehicle box has a
    containment of 1.0 even though its IoU with that vehicle is tiny.
    """
    area = box_area(inner)
    return intersection_area(inner, outer) / area if area > 0 else 0.0


def clip_box(box: Box, width: int, height: int) -> Box:
    """Clip a box to the image bounds ``[0, width] x [0, height]``."""
    x1, y1, x2, y2 = box
    return (
        min(max(x1, 0.0), width),
        min(max(y1, 0.0), height),
        min(max(x2, 0.0), width),
        min(max(y2, 0.0), height),
    )


def scale_box(box: Box, sx: float, sy: float) -> Box:
    """Scale a box by independent horizontal and vertical factors."""
    return (box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy)


def to_yolo(box: Box, width: int, height: int) -> Tuple[float, float, float, float]:
    """Convert a pixel box to normalised YOLO ``(cx, cy, w, h)``, clipping to the image.

    Raises:
        ValueError: If the image size is not positive.
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size {width}x{height}")
    x1, y1, x2, y2 = clip_box(box, width, height)
    return (
        (x1 + x2) / 2.0 / width,
        (y1 + y2) / 2.0 / height,
        (x2 - x1) / width,
        (y2 - y1) / height,
    )


@dataclass(frozen=True)
class Detection:
    """A single detector output.

    Attributes:
        box: Pixel box ``(x1, y1, x2, y2)``.
        score: Detector confidence in ``[0, 1]``.
        label: Unified class name (see :mod:`anpr.classes`).
        source: Name of the model that produced the detection.
    """

    box: Box
    score: float
    label: str
    source: str


@dataclass
class FusedDetection:
    """A cluster of detections from different models fused into one box.

    Attributes:
        box: Score-weighted average box of the members.
        score: Sum of member scores divided by the number of models (WBF convention), so a box
            found by only one of two models can score at most 0.5.
        label: Class with the highest summed score among the members.
        members: The individual detections in the cluster (at most one per model).
    """

    box: Box
    score: float
    label: str
    members: List[Detection] = field(default_factory=list)

    @property
    def sources(self) -> set[str]:
        """Return the names of the models that contributed to this box."""
        return {m.source for m in self.members}

    @property
    def n_sources(self) -> int:
        """Return how many distinct models agree on this box."""
        return len(self.sources)

    @property
    def label_agreement(self) -> bool:
        """Return True when every contributing model predicted the same class."""
        return len({m.label for m in self.members}) == 1


def _weighted_box(members: Sequence[Detection]) -> Box:
    total = sum(m.score for m in members)
    if total <= 0:
        total, weights = float(len(members)), [1.0] * len(members)
    else:
        weights = [m.score for m in members]
    coords = [sum(w * m.box[i] for w, m in zip(weights, members)) / total for i in range(4)]
    return (coords[0], coords[1], coords[2], coords[3])


def _majority_label(members: Sequence[Detection]) -> str:
    votes: Dict[str, float] = defaultdict(float)
    for m in members:
        votes[m.label] += m.score
    return max(votes.items(), key=lambda kv: kv[1])[0]


def fuse_detections(
    detections_by_model: Mapping[str, Sequence[Detection]],
    iou_threshold: float = 0.55,
) -> List[FusedDetection]:
    """Fuse detections from several models with class-agnostic Weighted Boxes Fusion.

    Matching is class-agnostic on purpose: COCO detectors often disagree on car vs. truck for
    SUVs and pickups, and we want those disagreements surfaced as one box with
    ``label_agreement == False`` rather than two overlapping boxes.

    Args:
        detections_by_model: Model name -> that model's detections (already NMS-ed).
        iou_threshold: Minimum IoU with a cluster's fused box for a detection to join it.

    Returns:
        Fused detections sorted by descending fused score.
    """
    n_models = max(len(detections_by_model), 1)
    all_dets = sorted(
        (d for dets in detections_by_model.values() for d in dets),
        key=lambda d: d.score,
        reverse=True,
    )
    clusters: List[List[Detection]] = []
    fused_boxes: List[Box] = []
    for det in all_dets:
        best_idx, best_iou = -1, iou_threshold
        for idx, (members, fbox) in enumerate(zip(clusters, fused_boxes)):
            if det.source in {m.source for m in members}:
                continue  # at most one box per model per cluster
            overlap = iou(det.box, fbox)
            if overlap >= best_iou:
                best_idx, best_iou = idx, overlap
        if best_idx < 0:
            clusters.append([det])
            fused_boxes.append(det.box)
        else:
            clusters[best_idx].append(det)
            fused_boxes[best_idx] = _weighted_box(clusters[best_idx])

    fused = [
        FusedDetection(
            box=fbox,
            score=sum(m.score for m in members) / n_models,
            label=_majority_label(members),
            members=list(members),
        )
        for members, fbox in zip(clusters, fused_boxes)
    ]
    return sorted(fused, key=lambda f: f.score, reverse=True)
