from types import SimpleNamespace

import numpy as np

from anpr.detection.trained import Prediction
from anpr.inference.two_stage import (
    PLATE_ID,
    VEHICLE_ID,
    TwoStageConfig,
    TwoStageDetector,
    deduplicate,
    padded_crop_box,
    plates_for_vehicle,
)


def test_padded_crop_box_pads_and_clips():
    assert padded_crop_box((100, 100, 200, 150), 0.1, 1000, 1000) == (90, 95, 210, 155)
    assert padded_crop_box((0, 0, 100, 100), 0.5, 120, 120) == (0, 0, 120, 120)


def test_plates_for_vehicle_maps_coordinates_and_rejects_neighbours():
    preds = [
        Prediction(1, 0.9, (10, 10, 30, 20)),  # inside the vehicle
        Prediction(1, 0.95, (0, 0, 4, 4)),  # centre outside the vehicle (neighbour)
        Prediction(0, 0.99, (5, 5, 40, 40)),  # a car prediction, ignored
        Prediction(1, 0.8, (12, 12, 28, 18)),  # second plate, dropped by max_plates=1
    ]
    out = plates_for_vehicle(preds, (100, 200), (105, 205, 140, 240), 1, conf=0.5)
    assert out == [Prediction(PLATE_ID, 0.9, (110, 210, 130, 220))]


def test_deduplicate_keeps_best_of_overlapping():
    a = Prediction(1, 0.9, (0, 0, 10, 10))
    b = Prediction(1, 0.7, (1, 0, 11, 10))
    c = Prediction(1, 0.8, (50, 50, 60, 60))
    assert deduplicate([b, a, c], 0.5) == [a, c]


class FakeVehicles:
    name = "veh"

    def predict(self, image):
        return [
            SimpleNamespace(box=(100.0, 100.0, 300.0, 250.0), score=0.9),
            SimpleNamespace(box=(400.0, 100.0, 450.0, 130.0), score=0.8),  # too narrow
            SimpleNamespace(box=(0.0, 0.0, 200.0, 200.0), score=0.2),  # low score
        ]


class FakePlates:
    name = "plate"

    def __init__(self):
        self.calls = []

    def predict_batch(self, images, conf=0.0):
        self.calls.append([im.shape for im in images])
        return [[Prediction(1, 0.9, (80, 100, 140, 115))] for _ in images]


def test_two_stage_detector_end_to_end():
    plates = FakePlates()
    det = TwoStageDetector(FakeVehicles(), plates, TwoStageConfig(min_vehicle_width=100))
    out = det.predict(np.zeros((500, 600, 3), np.uint8), conf=0.5)
    assert plates.calls == [[(180, 240, 3)]]  # one padded crop: 150*1.2 x 200*1.2
    vehicles = [p for p in out if p.class_id == VEHICLE_ID]
    found = [p for p in out if p.class_id == PLATE_ID]
    assert len(vehicles) == 2  # narrow vehicle still returned, low-score one dropped
    assert found == [Prediction(PLATE_ID, 0.9, (160, 185, 220, 200))]  # crop origin (80, 85)
    assert det.full_resolution


class FakeCarPlateModel:
    """Fine-tuned stand-in: a car on the full frame, a plate on any crop."""

    name = "ft"

    def predict(self, image, conf=0.0):
        if image.shape[:2] == (500, 600):  # the full frame
            return [Prediction(0, 0.9, (100, 100, 300, 250)), Prediction(1, 0.3, (0, 0, 5, 5))]
        return []

    def predict_batch(self, images, conf=0.0):
        return [[Prediction(1, 0.8, (80, 100, 140, 115))] for _ in images]


def test_same_fine_tuned_model_in_both_stages():
    from anpr.inference.two_stage import FineTunedVehicleSource

    model = FakeCarPlateModel()
    det = TwoStageDetector(
        FineTunedVehicleSource(model), model, TwoStageConfig(min_vehicle_width=100)
    )
    out = det.predict(np.zeros((500, 600, 3), np.uint8), conf=0.5)
    assert [p.class_id for p in out] == [VEHICLE_ID, PLATE_ID]  # full-frame plate not used
    assert out[1].box == (160, 185, 220, 200)
