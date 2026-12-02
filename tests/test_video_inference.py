from collections import Counter
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from anpr.inference.video import output_size, run_video, summarise_counts
from anpr.utils.viz import draw_predictions

NAMES = ("car", "plate")


def pred(cls, score, box):
    return SimpleNamespace(class_id=cls, score=score, box=box)


class FakeDetector:
    name = "fake"

    def predict(self, image, conf=0.0):
        h, w = image.shape[:2]
        return [pred(0, 0.9, (0, 0, w // 2, h // 2)), pred(1, 0.2, (1, 1, 5, 5))]


def test_output_size_keeps_aspect_and_even():
    assert output_size(3840, 2160, 1920) == (1920, 1080)
    assert output_size(641, 481, None) == (640, 480)
    assert output_size(800, 600, 1920) == (800, 600)


def test_summarise_counts():
    means, present = summarise_counts([Counter(car=2), Counter(car=1, plate=1)], NAMES)
    assert means == {"car": 1.5, "plate": 0.5}
    assert present == {"car": 1.0, "plate": 0.5}


def test_draw_predictions_returns_copy():
    img = np.zeros((100, 100, 3), np.uint8)
    out = draw_predictions(img, [pred(0, 0.9, (10, 10, 50, 50))], NAMES, header="hdr")
    assert out.shape == img.shape and out.any() and not img.any()


def test_run_video_end_to_end(tmp_path):
    src = tmp_path / "in.mp4"
    writer = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    if not writer.isOpened():
        pytest.skip("mp4v codec unavailable")
    for i in range(6):
        writer.write(np.full((48, 64, 3), i * 20, np.uint8))
    writer.release()

    stats = run_video(FakeDetector(), src, tmp_path / "out.mp4", NAMES, conf=0.5, n_samples=2)
    assert stats.frames == 6
    assert stats.detections_per_frame == {"car": 1.0, "plate": 0.0}  # plate below conf
    assert (tmp_path / "out.mp4").stat().st_size > 0
    assert len(stats.sample_frames) == 2

    strided = run_video(FakeDetector(), src, tmp_path / "s.mp4", NAMES, stride=2, max_frames=2)
    assert strided.frames == 2


def test_export_label():
    from pathlib import Path

    from anpr.detection.trained import export_label

    assert export_label(Path("w/rfdetr-small_fp16.trt")) == "TensorRT FP16"
    assert export_label(Path("w/model.onnx")) == "ONNX"
    assert export_label(Path("w/m_int8.engine")) == "TensorRT INT8"


def test_rfdetr_pre_resize_maps_boxes_back():
    from anpr.detection.trained import RfdetrDetector

    det = object.__new__(RfdetrDetector)  # no model needed for the resize maths
    det.pre_resize, det.input_hw = True, (512, 512)
    rgb, scale = det._prepare(np.zeros((1080, 1920, 3), np.uint8))
    assert rgb.shape == (512, 512, 3) and scale == (1920 / 512, 1080 / 512)
    fake = SimpleNamespace(class_id=[1], confidence=[0.9], xyxy=np.array([[256, 256, 512, 512]]))
    (p,) = RfdetrDetector._convert(fake, scale)
    assert p.box == (960, 540, 1920, 1080)

    det.pre_resize = False
    assert det._prepare(np.zeros((100, 200, 3), np.uint8))[1] == (1.0, 1.0)
