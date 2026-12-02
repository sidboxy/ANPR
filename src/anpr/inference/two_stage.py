"""Two-stage ANPR detection: find vehicles in the full frame, then plates in each vehicle crop.

Why two stages: the plate detector was trained on close-ups (one car filling ~2/3 of the image,
plates ~146 px wide at 640). In a wide traffic scene the whole frame is shrunk to the model
input and plates fall to ~40 px, outside the training distribution. Cropping each vehicle from
the *full-resolution* frame restores the training-like view: one car filling the image and a
plate a few hundred pixels wide.

Stage 2 is always the fine-tuned car + plate model. Stage 1 can be:

* the **same fine-tuned model** (:class:`FineTunedVehicleSource`): its *car* predictions on the
  whole frame give the crops, its *plate* predictions on the crops give the plates. One model,
  trained only on our data;
* a COCO-pretrained detector (:class:`anpr.detection.pretrained.PretrainedVehicleDetector`),
  which finds more of the small, distant cars in crowded scenes.

The pipeline exposes the same ``name`` / ``predict(image, conf)`` interface as the single
models, so :func:`anpr.inference.video.run_video` drives it unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

from anpr.detection.trained import Prediction
from anpr.geometry import Box, clip_box, iou

VEHICLE_ID = 0  # output class ids follow the car-only dataset: 0 = car, 1 = plate
PLATE_ID = 1


@dataclass(frozen=True)
class TwoStageConfig:
    """Settings for :class:`TwoStageDetector`.

    Attributes:
        vehicle_conf: Minimum stage-1 vehicle confidence.
        min_vehicle_width: Vehicles narrower than this (source pixels) are not searched for a
            plate. A frontal plate is ~20% of the car width, so below ~300 px (4K source) it
            is under ~60 px and too small to read. These vehicles are still returned.
        pad: Crop padding as a fraction of the vehicle box size on each side (context similar
            to the training images, where the car covers ~2/3 of the frame).
        plate_class_id: Plate class id of the stage-2 model.
        max_plates_per_vehicle: Highest-scoring plates kept per vehicle.
        dedup_iou: Plates found in two overlapping crops are merged above this IoU.
        batch_size: Vehicle crops per stage-2 forward pass (memory vs speed).
    """

    vehicle_conf: float = 0.4
    min_vehicle_width: int = 300
    pad: float = 0.1
    plate_class_id: int = 1
    max_plates_per_vehicle: int = 1
    dedup_iou: float = 0.5
    batch_size: int = 8


def padded_crop_box(box: Box, pad: float, width: int, height: int) -> Tuple[int, int, int, int]:
    """Expand ``box`` by ``pad`` x its size on each side, clip to the image, round to ints.

    Args:
        box: Vehicle box ``(x1, y1, x2, y2)``.
        pad: Fraction of the box width/height added on each side.
        width: Image width.
        height: Image height.

    Returns:
        Integer crop box inside the image.
    """
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * pad, (y2 - y1) * pad
    cx1, cy1, cx2, cy2 = clip_box((x1 - dx, y1 - dy, x2 + dx, y2 + dy), width, height)
    return int(cx1), int(cy1), int(np.ceil(cx2)), int(np.ceil(cy2))


def center_inside(inner: Box, outer: Box) -> bool:
    """Return True if the centre of ``inner`` lies inside ``outer``."""
    cx, cy = (inner[0] + inner[2]) / 2, (inner[1] + inner[3]) / 2
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def plates_for_vehicle(
    crop_predictions: Sequence[Prediction],
    crop_origin: Tuple[int, int],
    vehicle_box: Box,
    plate_class_id: int,
    conf: float,
    max_plates: int = 1,
) -> List[Prediction]:
    """Map a crop's plate predictions to frame coordinates and keep the vehicle's own plates.

    A padded crop can show a neighbour's plate; only plates whose centre lies inside the
    (unpadded) vehicle box are kept.

    Args:
        crop_predictions: Stage-2 predictions in crop pixel coordinates.
        crop_origin: ``(x0, y0)`` of the crop in the frame.
        vehicle_box: Vehicle box in frame coordinates.
        plate_class_id: Plate class id of the stage-2 model.
        conf: Minimum plate confidence.
        max_plates: Highest-scoring plates to keep.

    Returns:
        Plate predictions (class :data:`PLATE_ID`) in frame coordinates, best first.
    """
    x0, y0 = crop_origin
    plates = []
    for p in crop_predictions:
        if p.class_id != plate_class_id or p.score < conf:
            continue
        box = (p.box[0] + x0, p.box[1] + y0, p.box[2] + x0, p.box[3] + y0)
        if center_inside(box, vehicle_box):
            plates.append(Prediction(PLATE_ID, p.score, box))
    plates.sort(key=lambda p: p.score, reverse=True)
    return plates[:max_plates]


def deduplicate(predictions: Sequence[Prediction], iou_thr: float) -> List[Prediction]:
    """Greedy score-ordered suppression of overlapping predictions (same plate, two crops)."""
    kept: List[Prediction] = []
    for p in sorted(predictions, key=lambda p: p.score, reverse=True):
        if all(iou(p.box, k.box) < iou_thr for k in kept):
            kept.append(p)
    return kept


class FineTunedVehicleSource:
    """Use the car predictions of a fine-tuned car + plate model as stage-1 vehicles.

    Args:
        detector: Fine-tuned model with ``name`` and ``predict(image_bgr, conf)``.
        vehicle_class_id: Car class id of that model.
        conf: Minimum car confidence.
    """

    def __init__(self, detector, vehicle_class_id: int = 0, conf: float = 0.4) -> None:
        self.detector = detector
        self.vehicle_class_id = vehicle_class_id
        self.conf = conf
        self.name = detector.name

    def predict(self, image_bgr: np.ndarray) -> List[Prediction]:
        """Return the model's car predictions (objects with ``box`` and ``score``)."""
        return [
            p
            for p in self.detector.predict(image_bgr, conf=self.conf)
            if p.class_id == self.vehicle_class_id
        ]


class TwoStageDetector:
    """Vehicle detector on the full frame + plate detector on full-resolution vehicle crops.

    Args:
        vehicle_detector: Object whose ``predict(image)`` returns detections with ``box`` and
            ``score`` (e.g. :class:`anpr.detection.pretrained.PretrainedVehicleDetector`).
        plate_detector: Fine-tuned model with ``predict_batch(images, conf)``.
        config: Pipeline settings.
    """

    #: Tells :func:`anpr.inference.video.run_video` to pass the source-resolution frame.
    full_resolution = True

    def __init__(
        self, vehicle_detector, plate_detector, config: TwoStageConfig = TwoStageConfig()
    ):
        self.vehicle_detector = vehicle_detector
        self.plate_detector = plate_detector
        self.config = config
        self.name = f"{vehicle_detector.name} -> {plate_detector.name}"

    def predict(self, image_bgr: np.ndarray, conf: float = 0.4) -> List[Prediction]:
        """Detect vehicles and their plates.

        Args:
            image_bgr: Full-resolution BGR frame.
            conf: Plate confidence threshold.

        Returns:
            Vehicle predictions (class :data:`VEHICLE_ID`) followed by plate predictions
            (class :data:`PLATE_ID`), all in frame pixel coordinates.
        """
        cfg = self.config
        h, w = image_bgr.shape[:2]
        vehicles = [
            d for d in self.vehicle_detector.predict(image_bgr) if d.score >= cfg.vehicle_conf
        ]
        searchable = [v for v in vehicles if v.box[2] - v.box[0] >= cfg.min_vehicle_width]

        crop_boxes = [padded_crop_box(v.box, cfg.pad, w, h) for v in searchable]
        crops = [image_bgr[y1:y2, x1:x2] for x1, y1, x2, y2 in crop_boxes]
        crop_preds: List[List[Prediction]] = []
        for start in range(0, len(crops), cfg.batch_size):
            crop_preds += self.plate_detector.predict_batch(
                crops[start : start + cfg.batch_size], conf=conf
            )

        plates: List[Prediction] = []
        for vehicle, (x1, y1, _, _), preds in zip(searchable, crop_boxes, crop_preds):
            plates += plates_for_vehicle(
                preds, (x1, y1), vehicle.box, cfg.plate_class_id, conf, cfg.max_plates_per_vehicle
            )
        out = [Prediction(VEHICLE_ID, float(v.score), tuple(v.box)) for v in vehicles]
        return out + deduplicate(plates, cfg.dedup_iou)
