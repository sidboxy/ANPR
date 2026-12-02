"""Unified class taxonomy shared by every dataset, model and script in the project.

All source datasets are mapped onto this single label space so that detectors trained on a
merged dataset have one consistent set of class ids.
"""

from __future__ import annotations

from typing import Dict

#: Ordered class names; the index is the YOLO class id.
CLASS_NAMES: tuple[str, ...] = ("car", "two_wheeler", "auto", "bus", "truck", "plate")

#: Class name -> YOLO class id.
CLASS_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}

#: Vehicle classes (everything except the plate).
VEHICLE_CLASSES: tuple[str, ...] = tuple(n for n in CLASS_NAMES if n != "plate")

#: COCO-80 class id -> unified class name, for COCO-pretrained detectors.
#: COCO has no auto-rickshaw class; autos need an open-vocabulary model or manual labels.
COCO_TO_UNIFIED: Dict[int, str] = {2: "car", 3: "two_wheeler", 5: "bus", 7: "truck"}
