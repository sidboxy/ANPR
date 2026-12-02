"""Uniform inference wrappers around the fine-tuned detectors.

Every wrapper exposes ``predict(image_bgr, conf) -> List[Prediction]`` with pixel ``xyxy``
boxes and the dataset's class ids, so evaluation code never touches framework specifics.
Framework imports are lazy: the package works without either framework installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class Prediction:
    """One detection in pixel coordinates."""

    class_id: int
    score: float
    box: Tuple[float, float, float, float]


class UltralyticsDetector:
    """Fine-tuned Ultralytics YOLO model.

    Args:
        weights: Path to ``best.pt``.
        imgsz: Inference size (use the training size).
        device: Torch device string, or None for automatic.
        half: FP16 inference (about 2.5x faster on this GPU; use for video, not for metrics).
    """

    def __init__(
        self, weights: Path, imgsz: int = 640, device: Optional[str] = None, half: bool = False
    ) -> None:
        from ultralytics import YOLO

        self.name = f"YOLO ({Path(weights).parent.parent.name})"
        self.model = YOLO(str(weights))
        self.imgsz = imgsz
        self.device = device
        self.half = half

    def predict(self, image_bgr: np.ndarray, conf: float = 0.001) -> List[Prediction]:
        """Detect objects in a BGR image."""
        result = self.model.predict(
            image_bgr,
            conf=conf,
            imgsz=self.imgsz,
            device=self.device,
            half=self.half,
            verbose=False,
        )[0]
        return self._convert(result)

    def predict_batch(
        self, images_bgr: Sequence[np.ndarray], conf: float = 0.001
    ) -> List[List[Prediction]]:
        """Detect objects in several BGR images in one forward pass."""
        if not images_bgr:
            return []
        results = self.model.predict(
            list(images_bgr),
            conf=conf,
            imgsz=self.imgsz,
            device=self.device,
            half=self.half,
            verbose=False,
        )
        return [self._convert(r) for r in results]

    @staticmethod
    def _convert(result) -> List[Prediction]:
        boxes = result.boxes
        return [
            Prediction(int(c), float(s), tuple(map(float, b)))
            for c, s, b in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist())
        ]


#: Exported RF-DETR artifacts loaded through ``rfdetr.RFDETRInference``.
EXPORT_SUFFIXES = (".trt", ".engine", ".onnx")


def export_label(path: Path) -> str:
    """Return a short runtime label for an exported artifact, e.g. ``"TensorRT FP16"``."""
    path = Path(path)
    runtime = "ONNX" if path.suffix.lower() == ".onnx" else "TensorRT"
    stem = path.stem.lower()
    precision = next((p.upper() for p in ("fp16", "fp32", "int8") if p in stem), "")
    return f"{runtime} {precision}".strip()


class RfdetrDetector:
    """Fine-tuned RF-DETR model, as a PyTorch checkpoint or an exported engine.

    Exported artifacts (``.trt`` / ``.engine`` / ``.onnx``, see ``scripts/export_trt.py``) are
    run through ``rfdetr.RFDETRInference``, which applies the same preprocessing and decoding as
    the PyTorch model, so both give directly comparable predictions.

    RF-DETR squashes every input to a fixed square (512 x 512 for Small) with bilinear resizing.
    Its built-in resize of large inputs (4K frames, big crops) is slow; ``pre_resize=True`` does
    the same bilinear resize with OpenCV first and maps the boxes back, so the network input is
    unchanged but preprocessing is much faster.

    Args:
        weights: Fine-tuned checkpoint (``checkpoint_best_total.pth``) or exported artifact.
        size: Model size (``nano``, ``small``, ``medium``, ``base``, ``large``).
        resolution: Inference resolution (None = the model's default; checkpoints only).
        pre_resize: Resize inputs to the model resolution with OpenCV before inference.
    """

    def __init__(
        self,
        weights: Path,
        size: str = "small",
        resolution: Optional[int] = None,
        pre_resize: bool = False,
    ):
        import rfdetr

        weights = Path(weights)
        short = f"RF-DETR-{size[0].upper()}"
        self.pre_resize = pre_resize
        if weights.suffix.lower() in EXPORT_SUFFIXES:
            self.name = f"{short} {export_label(weights)}"
            self.model = rfdetr.RFDETRInference(str(weights))
            self.input_hw = tuple(self.model.runtime_info["default_shape"])
            return
        cls = getattr(rfdetr, f"RFDETR{size.capitalize()}")
        kwargs = {"pretrain_weights": str(weights)}
        if resolution:
            kwargs["resolution"] = resolution
        self.name = f"{short} ({weights.parent.name})"
        self.model = cls(**kwargs)
        res = self.model.model_config.resolution
        self.input_hw = (res, res)

    def _prepare(self, image_bgr: np.ndarray) -> Tuple[np.ndarray, Tuple[float, float]]:
        """Return the RGB model input and the ``(sx, sy)`` factors mapping boxes back."""
        h, w = image_bgr.shape[:2]
        if self.pre_resize and (h, w) != self.input_hw:
            th, tw = self.input_hw
            image_bgr = cv2.resize(image_bgr, (tw, th), interpolation=cv2.INTER_LINEAR)
            scale = (w / tw, h / th)
        else:
            scale = (1.0, 1.0)
        return np.ascontiguousarray(image_bgr[:, :, ::-1]), scale

    def predict(self, image_bgr: np.ndarray, conf: float = 0.001) -> List[Prediction]:
        """Detect objects in a BGR image."""
        rgb, scale = self._prepare(image_bgr)
        return self._convert(self.model.predict(rgb, threshold=conf), scale)

    def predict_batch(
        self, images_bgr: Sequence[np.ndarray], conf: float = 0.001
    ) -> List[List[Prediction]]:
        """Detect objects in several BGR images in one forward pass."""
        if not images_bgr:
            return []
        prepared = [self._prepare(im) for im in images_bgr]
        dets = self.model.predict([rgb for rgb, _ in prepared], threshold=conf)
        if not isinstance(dets, list):  # a single image may come back unwrapped
            dets = [dets]
        return [self._convert(d, scale) for d, (_, scale) in zip(dets, prepared)]

    @staticmethod
    def _convert(dets, scale: Tuple[float, float] = (1.0, 1.0)) -> List[Prediction]:
        sx, sy = scale
        return [
            Prediction(int(c), float(s), (b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy))
            for c, s, b in zip(dets.class_id, dets.confidence, dets.xyxy.tolist())
        ]
