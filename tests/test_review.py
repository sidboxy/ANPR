import pandas as pd
import pytest

from anpr.classes import CLASS_TO_ID
from anpr.data.review import (
    ReviewDecision,
    apply_decisions,
    build_review_groups,
    load_decisions,
    relabel_plate_owner,
    save_decisions,
    suggest_class,
)
from anpr.data.yolo_io import read_yolo_labels
from anpr.utils.viz import make_contact_sheet

CAR, TRUCK, PLATE = CLASS_TO_ID["car"], CLASS_TO_ID["truck"], CLASS_TO_ID["plate"]
# Owner truck box contains the plate; a background car does not.
LABEL = f"{TRUCK} 0.5 0.5 0.8 0.8\n{CAR} 0.9 0.1 0.1 0.1\n{PLATE} 0.5 0.7 0.2 0.05\n"


def row(image_id, plate, tier, owner="truck", score=0.4, split="test", reasons=""):
    return {
        "image_id": image_id,
        "plate_text": plate,
        "plate_valid": plate != "",
        "tier": tier,
        "owner_class": owner,
        "owner_score": score,
        "split": split,
        "reasons": reasons,
        "src_path": f"src/{image_id}.jpg",
    }


@pytest.fixture
def manifest():
    return pd.DataFrame(
        [
            row("v1", "MH01AB1234", "review", "truck", 0.4, reasons="owner_low_score"),
            row("v2", "MH01AB1234", "accept", "car", 0.9),
            row("v3", "MH01AB1234", "review", "car", 0.6, reasons="owner_class_disagreement"),
            row("o1", "KA01CD5678", "accept", "car", 0.9, split="train"),
            row("x1", "", "reject", "", 0.0, split="excluded", reasons="no_vehicle_detected"),
            row("t1", "TN01EF0001", "review", "car", 0.7, split="train"),
        ]
    )


def test_group_split_ignores_excluded_reject_frames():
    df = pd.DataFrame(
        [
            row("r1", "DL01AA0001", "reject", "", 0.0, split="excluded"),
            row("r2", "DL01AA0001", "review", "car", 0.6, split="val"),
        ]
    )
    assert build_review_groups(df)[0].split == "val"


def test_suggest_class_is_score_weighted():
    assert suggest_class(["truck", "car", "car"], [0.9, 0.5, 0.5]) == "car"
    assert suggest_class(["", ""], [0.0, 0.0]) == ""


def test_groups_merge_frames_and_skip_clean_vehicles(manifest):
    groups = build_review_groups(manifest)
    keys = [g.key for g in groups]
    assert "plate:KA01CD5678" not in keys  # nothing flagged
    vehicle = next(g for g in groups if g.key == "plate:MH01AB1234")
    assert vehicle.flagged_ids == ["v1", "v3"]
    assert vehicle.all_ids == ["v1", "v2", "v3"]
    assert vehicle.suggested_class == "car"  # 0.9 + 0.6 car vs 0.4 truck
    assert keys[0] == "plate:MH01AB1234"  # test split reviewed first


def test_decision_validation():
    with pytest.raises(ValueError):
        ReviewDecision("maybe")
    with pytest.raises(ValueError):
        ReviewDecision("accept", "plate")
    assert ReviewDecision("drop").owner_class == ""


def test_decisions_roundtrip(tmp_path):
    path = tmp_path / "d.json"
    decisions = {"plate:A": ReviewDecision("accept", "car"), "image:x": ReviewDecision("fix")}
    save_decisions(path, decisions)
    assert load_decisions(path) == decisions
    assert load_decisions(tmp_path / "missing.json") == {}


def test_relabel_plate_owner_changes_only_owner():
    text, changed = relabel_plate_owner(LABEL, CAR)
    assert changed
    classes = [line.split()[0] for line in text.splitlines()]
    assert classes == [str(CAR), str(CAR), str(PLATE)]


def test_relabel_without_owner_is_noop():
    label = f"{CAR} 0.1 0.1 0.1 0.1\n{PLATE} 0.8 0.8 0.1 0.05\n"
    assert relabel_plate_owner(label, TRUCK) == (label, False)


def test_apply_decisions_is_idempotent_and_propagates(tmp_path, manifest):
    labels = tmp_path / "labels"
    labels.mkdir()
    for image_id in manifest["image_id"]:
        (labels / f"{image_id}.txt").write_text(LABEL)
    decisions = {
        "plate:MH01AB1234": ReviewDecision("accept", "car"),
        "plate:TN01EF0001": ReviewDecision("fix"),
    }

    for _ in range(2):  # applying twice must give the same result
        out = apply_decisions(tmp_path, manifest, decisions).set_index("image_id")
        assert (tmp_path / "labels_auto").exists()
        for image_id in ("v1", "v2", "v3"):  # whole vehicle relabelled, incl. accepted frame
            assert read_yolo_labels(labels / f"{image_id}.txt")[0][0] == CAR
            assert out.at[image_id, "owner_class"] == "car"
            assert out.at[image_id, "tier"] == "accept"
        assert read_yolo_labels(labels / "o1.txt")[0][0] == TRUCK  # untouched vehicle
        assert out.at["t1", "tier"] == "fix"
        assert out.at["x1", "tier"] == "reject"  # undecided
        assert not out.at["x1", "reviewed"]

    # Revising a decision restores pristine labels first.
    apply_decisions(tmp_path, manifest, {"plate:MH01AB1234": ReviewDecision("drop")})
    assert read_yolo_labels(labels / "v1.txt")[0][0] == TRUCK


def test_contact_sheet_shape():
    import numpy as np

    imgs = [np.zeros((100, 200, 3), np.uint8)] * 4
    sheet = make_contact_sheet(imgs, ["h1", "h2"], ["f1"], cols=3, cell_size=(120, 80))
    assert sheet.shape[1] == 360  # 3 columns
    assert sheet.shape[0] == 2 * 80 + (2 * 26 + 8) + (26 + 8)
    assert make_contact_sheet([], cell_size=(50, 40)).shape == (40, 50, 3)
