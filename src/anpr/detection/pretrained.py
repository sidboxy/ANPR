"""Thin wrapper around COCO-pretrained Ultralytics detectors (YOLO11, RT-DETR).

The wrapper maps COCO class ids onto the project's unified vehicle classes and returns
framework-independent :class:`~anpr.geometry.Detection` objects, so the rest of the pipeline
never touches Ultralytics types.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from anpr.classes import COCO_TO_UNIFIED
from anpr.geometry import Detection


@dataclass
class DetectorConfig:
    """Inference settings for one pretrained detector.

    Attributes:
        name: Short model identifier used in caches and reports (e.g. ``"yolo11x"``).
        weights: Weights file or Ultralytics model name; downloaded on first use.
        conf: Minimum confidence returned by the model.
        iou: NMS IoU threshold (ignored by RT-DETR, which is NMS-free).
        imgsz: Inference image size.
        augment: Use test-time augmentation (supported by YOLO only).
        device: Torch device string, or None for automatic selection.
        half: FP16 inference (faster on GPU).
        class_map: COCO class id -> unified class name.
    """

    name: str
    weights: str
    conf: float = 0.2
    iou: float = 0.6
    imgsz: int = 640
    augment: bool = False
    device: Optional[str] = None
    half: bool = False
    class_map: Dict[int, str] = field(default_factory=lambda: dict(COCO_TO_UNIFIED))


class PretrainedVehicleDetector:
    """COCO-pretrained vehicle detector returning unified-class detections."""

    def __init__(self, config: DetectorConfig) -> None:
        self.config = config
        self._model = self._load(config.weights)

    @staticmethod
    def _load(weights: str) -> Any:
        # Imported lazily so that unit tests and light utilities do not require Ultralytics.
        from ultralytics import RTDETR, YOLO

        is_rtdetr = "rtdetr" in Path(weights).name.lower()
        return RTDETR(weights) if is_rtdetr else YOLO(weights)

    @property
    def name(self) -> str:
        """Return the detector's short name."""
        return self.config.name

    def predict(self, image_bgr: np.ndarray) -> List[Detection]:
        """Detect vehicles in a BGR image.

        Args:
            image_bgr: Image as an ``HxWx3`` uint8 BGR array (OpenCV convention).

        Returns:
            Detections restricted to the mapped vehicle classes.
        """
        cfg = self.config
        result = self._model.predict(
            image_bgr,
            conf=cfg.conf,
            iou=cfg.iou,
            imgsz=cfg.imgsz,
            augment=cfg.augment,
            classes=sorted(cfg.class_map),
            device=cfg.device,
            half=cfg.half,
            verbose=False,
        )[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        scores = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)
        return [
            Detection(
                box=tuple(float(v) for v in box),  # type: ignore[arg-type]
                score=float(score),
                label=cfg.class_map[cls],
                source=cfg.name,
            )
            for box, score, cls in zip(xyxy, scores, classes)
            if cls in cfg.class_map
        ]
