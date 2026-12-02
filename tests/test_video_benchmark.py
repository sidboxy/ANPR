import json

import pandas as pd
import pytest

from anpr.evaluation.video_benchmark import (
    build_ground_truth,
    load_run,
    map_tracks,
    review_frames,
    score_run,
    write_benchmark,
)

CAR_A = (0, 0, 400, 300)
CAR_B = (1000, 0, 1400, 300)
CAR_C = (2000, 0, 2400, 300)
PLATE_A = (150, 250, 250, 280)
PLATE_B = (1150, 250, 1250, 280)
PLATE_C = (2150, 250, 2250, 280)


def _write_run(path, frames):
    """frames: list of (cars [(box, track)], plates [(box, text, conf, track)])."""
    with path.open("w", encoding="utf-8") as f:
        for i, (cars, plates) in enumerate(frames):
            row = {
                "frame": i,
                "cars": [[*b, 0.9, t] for b, t in cars],
                "plates": [[*b, 0.9, text, conf, t] for b, text, conf, t in plates],
            }
            f.write(json.dumps(row) + "\n")


@pytest.fixture
def reviewed_run(tmp_path):
    """Car A split into tracks 1 and 3 (occlusion), car B = track 2, car C = track 4 (no plate)."""
    frames = []
    for i in range(10):
        cars = [(CAR_A, 1 if i < 5 else 3), (CAR_B, 2), (CAR_C, 4)]
        plates = [
            (PLATE_A, "GX150GJ" if i % 3 else "GX15OGI", 0.9, 1 if i < 5 else 3),
            (PLATE_B, "KH0522K", 0.8 if i else 0.95, 2),
        ]
        frames.append((cars, plates))
    path = tmp_path / "run.jsonl"
    _write_run(path, frames)
    return path


def test_load_run_parses_tracks_and_readings(reviewed_run):
    cars, plates = load_run(reviewed_run)
    assert len(cars) == 30 and set(cars["track"]) == {1, 2, 3, 4}
    assert len(plates) == 20 and plates["text"].iloc[1] == "KH0522K"


def test_review_frames_prefers_confident_reads_and_spreads():
    cars = pd.DataFrame({"frame": range(10), "x1": 0, "y1": 0, "x2": range(10, 20), "y2": 10})
    plates = pd.DataFrame(
        {"frame": range(10), "conf": [0.1] * 9 + [0.95], "x1": 0, "x2": 50, "y1": 0, "y2": 9}
    )
    frames = review_frames(cars, plates, k=4)
    assert frames[0] == 9 and len(frames) == 1  # only one reading >= 0.3 confidence
    plates["conf"] = 0.5
    plates.loc[4, "conf"] = 0.9
    frames = review_frames(cars, plates, k=4)
    assert frames[0] == 4 and len(set(frames)) == len(frames) and len(frames) == 4
    no_plates = review_frames(cars, plates.iloc[:0], k=6)
    assert no_plates[0] == 9 and len(no_plates) <= 3  # largest car first


def test_build_ground_truth_merges_split_tracks(reviewed_run):
    cars, _ = load_run(reviewed_run)
    labels = pd.DataFrame(
        {
            "track_id": [1, 2, 3, 4],
            "text": ["GX15 OGJ", "KH05ZZK", "GX15OGJ", ""],
            "status": ["plate", "plate", "plate", "partial"],
        }
    )
    veh, obs, unlabelled = build_ground_truth(labels, cars)
    assert veh["text"].tolist() == ["GX15OGJ", "KH05ZZK", ""]
    assert veh["tracks"].tolist() == ["1 3", "2", "4"]
    assert veh["first_frame"].tolist() == [0, 0, 0] and veh["last_frame"].tolist() == [9, 9, 9]
    assert len(obs) == 30 and unlabelled == []
    with pytest.raises(ValueError):
        build_ground_truth(labels.assign(status="maybe"), cars)
    with pytest.raises(ValueError):
        build_ground_truth(labels.assign(text=""), cars)


def test_map_tracks_by_box_overlap_and_detects_switches():
    gt = pd.DataFrame(
        [("v1", f, *CAR_A) for f in range(6)] + [("v2", f, *CAR_B) for f in range(6)],
        columns=["vehicle_id", "frame", "x1", "y1", "x2", "y2"],
    )
    # track 7 follows car A for 3 frames, then jumps to car B for 3 frames (identity switch)
    rows = [(f, 7, *(CAR_A if f < 3 else CAR_B), 0.9) for f in range(6)]
    rows += [(f, 8, *CAR_B, 0.9) for f in range(3)]
    cars = pd.DataFrame(rows, columns=["frame", "track", "x1", "y1", "x2", "y2", "score"])
    mapping, switched = map_tracks(cars, gt)
    assert mapping[8] == "v2" and mapping[7] in ("v1", "v2") and switched == [7]


def test_score_run_end_to_end(reviewed_run, tmp_path):
    cars, plates = load_run(reviewed_run)
    labels = pd.DataFrame(
        {
            "track_id": [1, 2, 3, 4],
            "text": ["GX15OGJ", "KH05ZZK", "GX15OGJ", ""],
            "status": ["plate", "plate", "plate", "partial"],
        }
    )
    veh, obs, _ = build_ground_truth(labels, cars)
    m, per_vehicle, reports = score_run(cars, plates, veh, obs, region="GB")
    # car A: both tracks vote GX15OGJ (after GB correction); car B: KH05ZZK
    assert m["readable_vehicles"] == 2 and m["accuracy"] == 1.0
    assert m["precision"] == 1.0 and m["capture_rate"] == 1.0 and m["mean_cer"] == 0.0
    assert m["tracking"]["fragmented_vehicles"] == 1  # car A was split into two tracks
    assert m["vehicles"]["partial"] == 1
    assert per_vehicle.set_index("gt").loc["GX15OGJ", "tracks"] == 2
    # without format rules the raw digits stay: both cars wrong
    raw, _, _ = score_run(cars, plates, veh, obs, region=None)
    assert raw["accuracy"] == 0.0 and raw["report_outcomes"] == {"wrong_text": 2}
    assert 0 < raw["mean_cer"] < 1
    single = m["per_vehicle_method_accuracy"]
    assert single["vote"] == 1.0 and set(single) == {
        "random_single_frame",
        "most_confident_frame",
        "vote",
    }
    widths = m["single_frame_by_plate_width"]
    assert widths["80-120px"]["reads"] == 20
    md = write_benchmark(tmp_path / "out", [("vote", m, per_vehicle, reports)], "header")
    assert "| vote | 2 | 100.0 |" in md.read_text(encoding="utf-8")
    assert (tmp_path / "out" / "vote_vehicles.csv").exists()


def test_score_run_counts_reports_on_partial_vehicles_as_errors(reviewed_run):
    cars, plates = load_run(reviewed_run)
    labels = pd.DataFrame(
        {"track_id": [1, 2, 3, 4], "text": ["", "KH05ZZK", "", ""], "status": ["partial"] * 1
         + ["plate"] + ["partial", "no_vehicle"]}
    )  # fmt: skip
    veh, obs, _ = build_ground_truth(labels, cars)
    m, _, reports = score_run(cars, plates, veh, obs, region="GB")
    assert m["readable_vehicles"] == 1 and m["accuracy"] == 1.0
    assert m["report_outcomes"]["on_partial_vehicle"] == 1  # car A: two tracks, one report
    assert m["precision"] == 0.5
