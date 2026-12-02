import pytest

from anpr.geometry import (
    Detection,
    box_area,
    clip_box,
    containment,
    fuse_detections,
    iou,
    to_yolo,
)


def det(box, score=0.9, label="car", source="a"):
    return Detection(box=box, score=score, label=label, source=source)


class TestBasics:
    def test_area_and_degenerate(self):
        assert box_area((0, 0, 10, 5)) == 50
        assert box_area((10, 10, 5, 5)) == 0

    def test_iou_identical_disjoint_partial(self):
        assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
        assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
        assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)

    def test_containment_is_asymmetric(self):
        plate, car = (40, 60, 60, 70), (0, 0, 100, 100)
        assert containment(plate, car) == pytest.approx(1.0)
        assert containment(car, plate) == pytest.approx(200 / 10000)

    def test_clip_box(self):
        assert clip_box((-5, -5, 120, 50), 100, 80) == (0, 0, 100, 50)

    def test_to_yolo(self):
        assert to_yolo((0, 0, 50, 100), 100, 200) == pytest.approx((0.25, 0.25, 0.5, 0.5))

    def test_to_yolo_rejects_bad_size(self):
        with pytest.raises(ValueError):
            to_yolo((0, 0, 1, 1), 0, 10)


class TestFusion:
    def test_agreeing_models_fuse_into_one_box(self):
        fused = fuse_detections(
            {
                "a": [det((0, 0, 100, 100), 0.8, source="a")],
                "b": [det((4, 4, 104, 104), 0.8, source="b")],
            }
        )
        assert len(fused) == 1
        assert fused[0].n_sources == 2
        assert fused[0].score == pytest.approx(0.8)
        assert fused[0].box == pytest.approx((2, 2, 102, 102))

    def test_single_model_box_is_penalised(self):
        fused = fuse_detections({"a": [det((0, 0, 10, 10), 0.9, source="a")], "b": []})
        assert fused[0].score == pytest.approx(0.45)
        assert fused[0].n_sources == 1

    def test_class_disagreement_is_kept_in_one_cluster(self):
        fused = fuse_detections(
            {
                "a": [det((0, 0, 100, 100), 0.9, "car", "a")],
                "b": [det((0, 0, 100, 100), 0.6, "truck", "b")],
            }
        )
        assert len(fused) == 1
        assert fused[0].label == "car"
        assert not fused[0].label_agreement

    def test_one_box_per_model_per_cluster(self):
        fused = fuse_detections({"a": [det((0, 0, 100, 100), 0.9), det((2, 2, 100, 100), 0.5)]})
        assert len(fused) == 2

    def test_empty_input(self):
        assert fuse_detections({}) == []
