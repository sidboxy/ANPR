import json
import queue
from multiprocessing import shared_memory

import cv2
import numpy as np
import pytest

from anpr.detection.trained import Prediction
from anpr.inference.encoder_process import STOP, EncoderJob, encoder_main
from anpr.inference.gpu_pipeline import PipelineConfig, collect_plates, select_crops, snap_even


def test_snap_even_grows_box_to_even_coordinates():
    assert snap_even((101, 51, 199, 149), 3840, 2160) == (100, 50, 200, 150)
    assert snap_even((0, 0, 3839, 2159), 3840, 2160) == (0, 0, 3840, 2160)  # clipped


def test_select_crops_filters_class_and_width():
    cfg = PipelineConfig(min_vehicle_width=300, pad=0.0)
    stage1 = [
        Prediction(0, 0.9, (100.0, 100.0, 500.0, 400.0)),  # wide car -> searched
        Prediction(0, 0.8, (600.0, 100.0, 700.0, 200.0)),  # narrow car -> not searched
        Prediction(1, 0.9, (150.0, 300.0, 250.0, 330.0)),  # plate on stage 1 -> ignored
    ]
    cars, searchable, crops = select_crops(stage1, cfg, 3840, 2160)
    assert len(cars) == 2 and all(c.class_id == 0 for c in cars)
    assert searchable == [cars[0]]
    assert crops == [(100, 100, 500, 400)]


def test_collect_plates_maps_crop_coordinates():
    cfg = PipelineConfig()
    car = Prediction(0, 0.9, (100.0, 100.0, 500.0, 400.0))
    crop_preds = [[Prediction(1, 0.8, (50.0, 200.0, 150.0, 230.0))]]
    (plate,) = collect_plates([car], [(90, 80, 510, 420)], crop_preds, cfg)
    assert plate.class_id == 1 and plate.box == (140.0, 280.0, 240.0, 310.0)


def _run_encoder(tmp_path, messages, write_video):
    shape = (48, 64, 3)
    shms = [shared_memory.SharedMemory(create=True, size=int(np.prod(shape))) for _ in range(2)]
    try:
        for i, s in enumerate(shms):
            np.ndarray(shape, np.uint8, buffer=s.buf)[:] = 40 * (i + 1)
        job = EncoderJob(
            shm_names=[s.name for s in shms],
            frame_shape=shape,
            out_path=str(tmp_path / "out.mp4"),
            fps=10.0,
            write_video=write_video,
            producers=2,
            scale=(0.5, 0.5),
            title="test",
            encoder="cpu",
        )
        msg_q, free_q, report_q = queue.Queue(), queue.Queue(), queue.Queue()
        for m in messages:
            msg_q.put(m)
        encoder_main(job, msg_q, free_q, report_q)
        assert report_q.get() == "READY"
        report = report_q.get()
        freed = sorted(free_q.get_nowait() for _ in range(free_q.qsize()))
        return report, freed
    finally:
        for s in shms:
            s.close()
            s.unlink()


def test_encoder_writes_frames_in_sequence_order(tmp_path):
    car = (10.0, 10.0, 60.0, 50.0, 0.9)
    plate = (20.0, 40.0, 40.0, 46.0, 0.8)
    messages = [  # out of order, two producers
        (1, 2, 1, [car], [], 30.0),
        STOP,
        (0, 0, 0, [car], [plate], 25.0),
        STOP,
    ]
    report, freed = _run_encoder(tmp_path, messages, write_video=True)
    assert report.error is None and report.frames == 2
    assert report.counts == [{"car": 1, "plate": 1}, {"car": 1, "plate": 0}]
    assert freed == [0, 1]  # both shared slots returned to the producer
    rows = [json.loads(line) for line in (tmp_path / "out.jsonl").read_text().splitlines()]
    assert [r["frame"] for r in rows] == [0, 2]
    cap = cv2.VideoCapture(str(tmp_path / "out.mp4"))
    if not cap.isOpened():
        pytest.skip("mp4v codec unavailable")
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 2


def test_encoder_without_video_only_writes_jsonl(tmp_path):
    messages = [(0, 0, None, [], [], 10.0), STOP, STOP]
    report, freed = _run_encoder(tmp_path, messages, write_video=False)
    assert report.frames == 1 and freed == [] and report.encoder == "none"
    assert not (tmp_path / "out.mp4").exists()
    assert (tmp_path / "out.jsonl").exists()
