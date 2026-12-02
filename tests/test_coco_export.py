import json

import cv2
import numpy as np

from anpr.data.coco_export import export_rfdetr_dataset, yolo_split_to_coco


def make_dataset(root):
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    cv2.imwrite(str(root / "images" / "a.jpg"), np.zeros((50, 100, 3), np.uint8))
    (root / "labels" / "a.txt").write_text("0 0.5 0.5 0.4 0.6\n1 0.5 0.8 0.2 0.1\n")
    (root / "train.txt").write_text((root / "images" / "a.jpg").as_posix() + "\n")
    return root


def test_yolo_split_to_coco_pixel_boxes(tmp_path):
    root = make_dataset(tmp_path)
    coco = yolo_split_to_coco([root / "images" / "a.jpg"], ["car", "plate"])
    assert coco["images"][0] == {"id": 1, "file_name": "a.jpg", "width": 100, "height": 50}
    car = coco["annotations"][0]
    assert car["bbox"] == [30.0, 10.0, 40.0, 30.0]
    assert car["area"] == 1200.0
    assert [c["name"] for c in coco["categories"]] == ["car", "plate"]


def test_export_rfdetr_layout(tmp_path):
    root = make_dataset(tmp_path / "src")
    counts = export_rfdetr_dataset(
        {"train": root / "train.txt"}, ["car", "plate"], tmp_path / "out"
    )
    assert counts == {"train": 1}
    folder = tmp_path / "out" / "train"
    assert (folder / "a.jpg").exists()
    coco = json.loads((folder / "_annotations.coco.json").read_text())
    assert len(coco["annotations"]) == 2
