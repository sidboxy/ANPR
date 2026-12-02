import numpy as np
import pytest
import torch

from anpr.data.plate_text import correct_gb_plate, extract_plate, is_valid_gb_plate
from anpr.recognition.voting import PlateVoter
from anpr.tracking.iou_tracker import IouTracker, greedy_match, iou_matrix
from anpr.tracking.plate_tracker import (
    PLATE_COLUMNS,
    PlateTracker,
    merge_by_plate,
    plate_owners,
    write_csv,
)

# -- GB plate format ----------------------------------------------------------------------


@pytest.mark.parametrize("plate", ["GX15 OGJ", "KH05ZZK", "A123BCD", "ABC123D"])
def test_valid_gb_plates(plate):
    assert is_valid_gb_plate(plate)


@pytest.mark.parametrize("plate", ["GX150GJ", "KH0522K", "LUP", "MH01AB1234"])
def test_invalid_gb_plates(plate):
    assert not is_valid_gb_plate(plate)


@pytest.mark.parametrize(
    ("raw", "fixed"),
    [
        ("GX150GJ", "GX15OGJ"),  # O and 0 share a glyph on GB plates
        ("KH0522K", "KH05ZZK"),  # Z read as 2
        ("WG652FX", "WG65ZFX"),
        ("6X15OGJ", "GX15OGJ"),  # letter position read as a digit
        ("GXI5OGJ", "GX15OGJ"),  # digit position read as a letter
        ("A123BCD", "A123BCD"),  # valid older (prefix) format is not forced into the new one
        ("HN14C", "HN14C"),  # partial reading: not 7 long, left alone
    ],
)
def test_correct_gb_plate(raw, fixed):
    assert correct_gb_plate(raw) == fixed
    assert extract_plate(raw, "GB") == fixed


# -- tracker ------------------------------------------------------------------------------


def test_iou_matrix_and_greedy_match():
    a = [(0, 0, 10, 10), (20, 0, 30, 10)]
    b = [(21, 0, 31, 10), (0, 0, 10, 10)]
    m = iou_matrix(a, b)
    assert m.shape == (2, 2) and m[0, 1] == 1.0 and m[0, 0] == 0.0
    assert sorted(greedy_match(m, 0.3)) == [(0, 1), (1, 0)]
    assert iou_matrix([], b).shape == (0, 2)
    assert greedy_match(np.zeros((0, 2)), 0.3) == []


def test_tracker_keeps_ids_of_moving_boxes():
    tracker = IouTracker(iou_threshold=0.3, max_missed=2)
    ids = [
        tracker.update([(10 * f, 0, 10 * f + 40, 40), (500, 500, 540, 540)], f) for f in range(6)
    ]
    assert all(i == ids[0] for i in ids) and ids[0] == [1, 2]


def test_tracker_velocity_bridges_a_missed_frame():
    # 30 px per frame on a 100 px box (IoU 0.54 between frames): after a missed frame the IoU
    # with the last box is 0.25 (< 0.3), the constant-velocity prediction still overlaps fully.
    tracker = IouTracker(iou_threshold=0.3, max_missed=3)
    for f in range(3):
        assert tracker.update([(30 * f, 0, 30 * f + 100, 40)], f) == [1]
    assert tracker.update([], 3) == []
    assert tracker.update([(120, 0, 220, 40)], 4) == [1]


def test_tracker_does_not_match_tracks_lost_longer_than_max_missed():
    tracker = IouTracker(max_missed=2)
    tracker.update([(0, 0, 10, 10)], 0)
    assert tracker.update([(0, 0, 10, 10)], 5) == [2]  # frame gap without update() calls


def test_tracker_ends_tracks_after_max_missed():
    tracker = IouTracker(max_missed=1)
    tracker.update([(0, 0, 10, 10)], 0)
    tracker.update([], 1)
    tracker.update([], 2)
    assert tracker.update([(0, 0, 10, 10)], 3) == [2]
    assert [t.track_id for t in tracker.all_tracks()] == [1, 2]


# -- voting -------------------------------------------------------------------------------


def test_voter_majority_beats_single_confident_misread():
    voter = PlateVoter("GB")
    for _ in range(3):
        voter.add("MW51VSU", 0.6, 1)
    voter.add("MA51VSU", 0.84, 2)
    vote = voter.result()
    assert vote.text == "MW51VSU" and vote.support == 3 and vote.reads == 4
    assert vote.best_text == "MA51VSU" and vote.best_frame == 2  # best single crop is wrong
    assert 0 < vote.share < 1 and vote.valid


def test_voter_postprocesses_and_downweights_invalid_reads():
    voter = PlateVoter("GB")
    voter.add("GX150GJ", 0.5)  # corrected to the valid GX15OGJ
    voter.add("GX15OG", 0.9)  # partial: invalid format, weight x0.25
    voter.add("AB", 0.99)  # too short: ignored
    assert voter.result().text == "GX15OGJ" and voter.reads == 2


def test_voter_without_region_and_empty():
    assert PlateVoter().result() is None
    voter = PlateVoter()
    voter.add("ab-12 cd", 0.5)
    assert voter.result().text == "AB12CD"


# -- plate ownership + per-car voting -----------------------------------------------------


def test_plate_owner_is_smallest_containing_car():
    near = (0, 100, 400, 400, 0.9)  # closer car, its box also covers the plate of the car behind
    far = (50, 0, 300, 150, 0.9)
    rear_plate = (150, 110, 200, 125, 0.8)
    front_plate = (150, 350, 220, 370, 0.8)
    stray = (900, 900, 950, 920, 0.8)
    assert plate_owners([rear_plate, front_plate, stray], [near, far], [7, 8]) == [8, 7, 0]


def test_plate_tracker_votes_per_car_and_merges_split_tracks(tmp_path):
    pt = PlateTracker("GB", max_missed=1)
    car = (0, 0, 400, 300, 0.9)
    plate = (150, 250, 250, 280, 0.9)
    for f in range(3):
        ids, owners, texts = pt.update(f, [car], [(*plate, "GX150GJ", 0.9)])
    assert ids == [1] and owners == [1] and texts == ["GX15OGJ"]
    assert pt.label(1) == "#1 GX15OGJ"
    # the car is lost for longer than max_missed, then found again: a new track, same plate
    for f in range(10, 12):
        ids, _, _ = pt.update(f, [car], [(*plate, "GX15OGJ", 0.8)])
    assert ids == [2]
    pt.update(12, [(600, 0, 900, 300, 0.9)], [(700, 250, 800, 280, 0.9, "AB12CDE", 0.9)])
    assert pt.label(3).endswith("?")  # one reading: not final yet
    rows = pt.rows()
    assert [r["track_id"] for r in rows] == [1, 2, 3]
    plates = merge_by_plate(rows, min_support=2)
    assert len(plates) == 1
    assert plates[0]["plate"] == "GX15OGJ" and plates[0]["track_ids"] == "1 2"
    assert plates[0]["support"] == 5 and plates[0]["last_frame"] == 11
    summary = pt.summary(rows, plates)
    assert summary["car_tracks"] == 3 and summary["plates"] == 1 and summary["plate_reads"] == 6
    write_csv(tmp_path / "p.csv", plates, PLATE_COLUMNS)
    assert (tmp_path / "p.csv").read_text().splitlines()[0].startswith("plate,valid_format")


def test_plate_tracker_without_ocr_fields():
    pt = PlateTracker()
    ids, owners, texts = pt.update(0, [(0, 0, 10, 10, 0.9)], [(2, 2, 5, 5, 0.9)])
    assert ids == [1] and owners == [1] and texts == [None] and pt.rows() == []


# -- GPU crop path matches the training preprocessing -------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_fill_ocr_input_matches_cpu_preprocessing_at_4k_coordinates():
    from anpr.inference.gpu_pipeline import fill_ocr_input
    from anpr.recognition.data import to_input

    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (3, 120, 3840), dtype=np.uint8)  # noise: any offset shows
    frame = torch.from_numpy(rgb).cuda()
    boxes = [(3001, 30, 3201, 80), (2500, 10, 2565, 60), (5, 5, 120, 100)]  # down/up-scaling
    out = torch.zeros((4, 3, 32, 128), device="cuda")
    rois = torch.tensor([(0, *b) for b in boxes], dtype=torch.float32, device="cuda")
    fill_ocr_input(frame[None].half(), rois, out)
    bgr = np.ascontiguousarray(rgb.transpose(1, 2, 0)[..., ::-1])
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        ref = to_input(bgr[y1:y2, x1:x2], (32, 128))
        # OpenCV uses fixed-point weights: at most one grey level apart
        assert np.abs(out[i].cpu().numpy() - ref).max() <= 1.01 / 127.5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_bilinear_crops_matches_per_crop_interpolate():
    import torch.nn.functional as F  # noqa: N812

    from anpr.inference.gpu_ops import bilinear_crops

    frame = torch.randint(0, 256, (3, 200, 3840), dtype=torch.uint8, device="cuda").half()
    boxes = [(2900, 0, 3840, 200), (100, 50, 300, 90)]
    out = torch.zeros((3, 3, 64, 64), device="cuda")
    got = bilinear_crops(
        frame, torch.tensor(boxes, dtype=torch.float32, device="cuda"), (64, 64), out
    )
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        ref = F.interpolate(
            frame[None, :, y1:y2, x1:x2].float(),
            size=(64, 64),
            mode="bilinear",
            align_corners=False,
        )[0]
        assert torch.allclose(got[i], ref, atol=1e-3)
