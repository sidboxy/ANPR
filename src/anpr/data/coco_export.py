"""Export a YOLO-format dataset (split lists + label files) to COCO JSON.

COCO JSON serves two purposes:

* RF-DETR trains on the Roboflow COCO layout: ``<root>/{train,valid,test}/`` each holding the
  images and an ``_annotations.coco.json`` file.
* Both detectors are evaluated against the *same* COCO ground truth with pycocotools, so YOLO
  and RF-DETR numbers are directly comparable.

Category ids are the YOLO class ids (``car`` = 0, ``plate`` = 1). Images are hard-linked into
the split folders when possible, so the export costs almost no disk space.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Sequence

import cv2
import numpy as np

from anpr.data.yolo_io import read_yolo_labels

#: Roboflow/RF-DETR folder name for each split.
RFDETR_SPLIT_DIRS: Dict[str, str] = {"train": "train", "val": "valid", "test": "test"}
ANNOTATION_FILE = "_annotations.coco.json"


def image_size(path: Path) -> tuple:
    """Return ``(width, height)`` of an image (Unicode-safe)."""
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Unreadable image: {path}")
    return image.shape[1], image.shape[0]


def label_path_for(image_path: Path) -> Path:
    """YOLO convention: ``.../images/x.jpg`` -> ``.../labels/x.txt``."""
    return image_path.parent.parent / "labels" / f"{image_path.stem}.txt"


def yolo_split_to_coco(image_paths: Sequence[Path], class_names: Sequence[str]) -> dict:
    """Build a COCO dict for one split.

    Args:
        image_paths: Images of the split; labels are found with :func:`label_path_for`.
        class_names: Class id -> name.

    Returns:
        COCO dict with ``images`` (``file_name`` = image file name), ``annotations`` (absolute
        pixel ``[x, y, w, h]`` boxes) and ``categories``.
    """
    images: List[dict] = []
    annotations: List[dict] = []
    # Ids start at 1: pycocotools treats annotation id 0 as 'unmatched'.
    for image_id, path in enumerate(image_paths, start=1):
        width, height = image_size(path)
        images.append({"id": image_id, "file_name": path.name, "width": width, "height": height})
        for cls, cx, cy, w, h in read_yolo_labels(label_path_for(path)):
            bw, bh = w * width, h * height
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": image_id,
                    "category_id": int(cls),
                    "bbox": [
                        round((cx - w / 2) * width, 2),
                        round((cy - h / 2) * height, 2),
                        round(bw, 2),
                        round(bh, 2),
                    ],
                    "area": round(bw * bh, 2),
                    "iscrowd": 0,
                }
            )
    categories = [
        {"id": i, "name": name, "supercategory": "objects"} for i, name in enumerate(class_names)
    ]
    return {"images": images, "annotations": annotations, "categories": categories}


def read_split_list(path: Path) -> List[Path]:
    """Read an Ultralytics split list (one absolute image path per line)."""
    return [Path(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line]


def _link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def export_rfdetr_dataset(
    split_lists: Dict[str, Path], class_names: Sequence[str], out_dir: Path
) -> Dict[str, int]:
    """Write the RF-DETR/Roboflow COCO layout (split folders are recreated).

    Args:
        split_lists: ``train``/``val``/``test`` -> split list file.
        class_names: Class id -> name.
        out_dir: Output root.

    Returns:
        Number of images per exported split.
    """
    out_dir = Path(out_dir)
    counts = {}
    for split, list_file in split_lists.items():
        folder = out_dir / RFDETR_SPLIT_DIRS[split]
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        images = read_split_list(list_file)
        for path in images:
            _link_or_copy(path, folder / path.name)
        coco = yolo_split_to_coco(images, class_names)
        (folder / ANNOTATION_FILE).write_text(json.dumps(coco), encoding="utf-8")
        counts[split] = len(images)
    return counts
