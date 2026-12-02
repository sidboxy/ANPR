"""Decision logic for auto-labelling vehicles in images that only have plate annotations.

The detectors themselves live in :mod:`anpr.detection.pretrained`; this module is pure logic
(no model or image I/O) so it can be unit-tested with synthetic boxes.

Each image gets a quality tier:

* ``accept`` - all models agree, confidently, and the annotated plate sits inside a vehicle.
* ``review`` - usable but uncertain; a human should glance at it before training.
* ``reject`` - no vehicle detected; needs manual labelling or exclusion.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Sequence

from anpr.geometry import Box, FusedDetection, box_area, containment


class Tier(str, Enum):
    """Label-quality tier assigned to an auto-labelled image."""

    ACCEPT = "accept"
    REVIEW = "review"
    REJECT = "reject"


@dataclass(frozen=True)
class TierConfig:
    """Thresholds for tier assignment.

    Attributes:
        keep_score: Fused boxes below this score are discarded as noise. With two models a
            box seen by only one model has fused score ``conf / 2``, so 0.25 keeps single-model
            boxes with confidence >= 0.5.
        accept_score: Minimum fused score of the plate's vehicle for ``accept``.
        min_containment: Minimum fraction of the plate box that must lie inside a vehicle box
            for that vehicle to own the plate.
        extra_vehicle_review_score: Vehicles other than the plate owner that are found by only
            some models trigger review if their fused score is at least this.
    """

    keep_score: float = 0.25
    accept_score: float = 0.5
    min_containment: float = 0.8
    extra_vehicle_review_score: float = 0.3


@dataclass
class LabelDecision:
    """Result of auto-labelling one image.

    Attributes:
        tier: Quality tier.
        vehicles: Fused vehicle boxes kept as labels.
        owner: The vehicle that contains the annotated plate, if any.
        reasons: Machine-readable reasons for a non-``accept`` tier.
    """

    tier: Tier
    vehicles: List[FusedDetection]
    owner: Optional[FusedDetection]
    reasons: List[str] = field(default_factory=list)


def select_plate_owner(
    plate_box: Box, vehicles: Sequence[FusedDetection], min_containment: float = 0.8
) -> Optional[FusedDetection]:
    """Return the vehicle that a plate belongs to, or None.

    The owner is the vehicle with the highest plate containment above ``min_containment``.
    Ties (plate inside several overlapping vehicles, e.g. a car in front of a bus) are broken
    by preferring the *smallest* vehicle, since the tighter box is the nearer object.
    """
    candidates = [
        (containment(plate_box, v.box), -box_area(v.box), v)
        for v in vehicles
        if containment(plate_box, v.box) >= min_containment
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda c: (round(c[0], 2), c[1]))[2]


def decide_labels(
    plate_boxes: Sequence[Box],
    fused: Sequence[FusedDetection],
    n_models: int,
    config: TierConfig = TierConfig(),
) -> LabelDecision:
    """Assign vehicle labels and a quality tier for one image.

    Args:
        plate_boxes: Ground-truth plate boxes for the image (pixels).
        fused: Fused vehicle detections from all models.
        n_models: Number of models that were run (for the agreement check).
        config: Tier thresholds.

    Returns:
        The labelling decision. ``owner`` refers to the first plate's vehicle.
    """
    vehicles = [f for f in fused if f.score >= config.keep_score]
    if not vehicles:
        return LabelDecision(Tier.REJECT, [], None, ["no_vehicle_detected"])

    reasons: List[str] = []
    owners = [select_plate_owner(p, vehicles, config.min_containment) for p in plate_boxes]
    if any(o is None for o in owners):
        reasons.append("plate_not_inside_vehicle")

    for owner in {id(o): o for o in owners if o is not None}.values():
        if owner.n_sources < n_models:
            reasons.append("owner_single_model")
        if owner.score < config.accept_score:
            reasons.append("owner_low_score")
        if not owner.label_agreement:
            reasons.append("owner_class_disagreement")

    owner_ids = {id(o) for o in owners if o is not None}
    if any(
        id(v) not in owner_ids
        and v.n_sources < n_models
        and v.score >= config.extra_vehicle_review_score
        for v in vehicles
    ):
        reasons.append("unconfirmed_extra_vehicle")

    reasons = sorted(set(reasons))
    tier = Tier.ACCEPT if not reasons else Tier.REVIEW
    primary_owner = owners[0] if owners else None
    return LabelDecision(tier, vehicles, primary_owner, reasons)
