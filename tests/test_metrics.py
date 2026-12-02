import pytest

from anpr.evaluation.metrics import image_recall, threshold_metrics, xywh_iou

GT = {
    "images": [{"id": 0, "file_name": "a.jpg", "width": 100, "height": 100}],
    "annotations": [
        {
            "id": 1,
            "image_id": 0,
            "category_id": 0,
            "bbox": [10, 10, 50, 50],
            "area": 2500,
            "iscrowd": 0,
        },
        {
            "id": 2,
            "image_id": 0,
            "category_id": 1,
            "bbox": [20, 50, 20, 5],
            "area": 100,
            "iscrowd": 0,
        },
    ],
    "categories": [{"id": 0, "name": "car"}, {"id": 1, "name": "plate"}],
}


def det(cat, bbox, score):
    return {"image_id": 0, "category_id": cat, "bbox": bbox, "score": score}


def test_xywh_iou():
    assert xywh_iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1)
    assert xywh_iou([0, 0, 10, 10], [5, 0, 10, 10]) == pytest.approx(50 / 150)
    assert xywh_iou([0, 0, 1, 1], [5, 5, 1, 1]) == 0


def test_threshold_metrics_counts_duplicates_as_false_positives():
    dets = [
        det(0, [10, 10, 50, 50], 0.9),
        det(0, [11, 10, 50, 50], 0.8),
        det(1, [0, 0, 5, 5], 0.9),
    ]
    m = threshold_metrics(GT, dets, conf=0.5)
    assert m["car"]["tp"] == 1 and m["car"]["fp"] == 1 and m["car"]["recall"] == 1
    assert m["plate"]["tp"] == 0 and m["plate"]["fn"] == 1


def test_threshold_filters_low_scores():
    m = threshold_metrics(GT, [det(0, [10, 10, 50, 50], 0.3)], conf=0.5)
    assert m["car"]["tp"] == 0


def test_image_recall():
    assert image_recall(GT, [det(1, [20, 50, 20, 5], 0.9)], "plate") == 1.0
    assert image_recall(GT, [], "plate") == 0.0


def test_coco_metrics_perfect_detection():
    pytest.importorskip("pycocotools")
    from anpr.evaluation.metrics import coco_metrics

    dets = [det(0, [10, 10, 50, 50], 0.9), det(1, [20, 50, 20, 5], 0.9)]
    m = coco_metrics(GT, dets)
    assert m["all"]["AP50"] == pytest.approx(1.0)
    assert m["plate"]["AP50-95"] == pytest.approx(1.0)
