import pandas as pd
import pytest

from anpr.classes import CLASS_TO_ID
from anpr.data import analysis as eda
from anpr.utils.report import df_to_markdown, pct

CAR, TRUCK, PLATE = CLASS_TO_ID["car"], CLASS_TO_ID["truck"], CLASS_TO_ID["plate"]


def mrow(image_id, tier, owner, plate="MH01AB1234", valid=True, split="train", reasons=""):
    return {
        "image_id": image_id,
        "source": "video_images",
        "split": split,
        "width": 1280,
        "height": 640,
        "tier": tier,
        "owner_class": owner,
        "owner_score": 0.9 if tier == "accept" else 0.4,
        "plate_text": plate,
        "plate_text_raw": plate,
        "plate_valid": valid,
        "plate_unreadable": False,
        "plate_state": plate[:2] if valid else "",
        "reasons": reasons,
    }


@pytest.fixture
def dataset(tmp_path):
    manifest = pd.DataFrame(
        [
            mrow("a", "accept", "car"),
            mrow("b", "accept", "car"),  # same plate as "a" (video frame)
            mrow("c", "review", "truck", "KA01CD5678", reasons="owner_low_score;x"),
            mrow("d", "reject", "", "TERRANO", valid=False, split="excluded"),
        ]
    )
    labels = tmp_path / "labels"
    labels.mkdir()
    owner_and_plate = f"{CAR} 0.5 0.5 0.8 0.8\n{CAR} 0.95 0.1 0.05 0.1\n{PLATE} 0.5 0.7 0.1 0.05\n"
    (labels / "a.txt").write_text(owner_and_plate)
    (labels / "b.txt").write_text(owner_and_plate)
    (labels / "c.txt").write_text(f"{TRUCK} 0.5 0.5 0.8 0.8\n{PLATE} 0.5 0.7 0.1 0.05\n")
    (labels / "d.txt").write_text(f"{PLATE} 0.5 0.5 0.1 0.05\n")
    return tmp_path, manifest


def test_load_objects_geometry_and_owner(dataset):
    root, manifest = dataset
    obj = eda.load_objects(root, manifest)
    assert len(obj) == 9
    plate = obj[(obj.image_id == "a") & (obj["class"] == "plate")].iloc[0]
    assert plate.w_px == pytest.approx(128)  # 0.1 * 1280
    assert plate.w_px_640 == pytest.approx(64)  # longest side 1280 -> 640
    owners = obj[obj.is_owner]
    assert set(owners.image_id) == {"a", "b", "c"}
    assert (obj[(obj.image_id == "a") & obj.is_owner]["w"] == 0.8).all()  # not the tiny car


def test_size_bucket():
    assert eda.size_bucket(31**2) == "small"
    assert eda.size_bucket(50**2) == "medium"
    assert eda.size_bucket(100**2) == "large"


def test_class_and_owner_tables(dataset):
    root, manifest = dataset
    obj = eda.load_objects(root, manifest)
    classes = eda.class_table(obj, "tier")
    assert list(classes.index[:2]) == ["car", "truck"]  # canonical class order
    assert classes.at["car", "accept"] == 4
    assert classes.at["total", "total"] == len(obj)
    owners = eda.owner_class_table(manifest)
    assert owners.at["none", "reject"] == 1
    assert list(owners.index) == ["car", "truck", "none", "total"]
    assert eda.images_with_class(obj).at["car", "accept"] == 2


def test_reasons_are_exploded(dataset):
    _, manifest = dataset
    reasons = eda.reasons_table(manifest)
    assert reasons.at["owner_low_score", "truck"] == 1
    assert "x" in reasons.index


def test_plate_text_statistics(dataset):
    _, manifest = dataset
    summary = eda.plate_text_summary(manifest)
    assert summary["unique_valid_plates"] == 2
    assert summary["images_per_plate_max"] == 2
    assert eda.images_per_plate(manifest)["2"] == 1
    assert eda.state_distribution(manifest).to_dict() == {"MH": 1, "KA": 1}
    freq = eda.char_frequency(manifest)
    assert list(freq.index[:1]) == ["0"]  # digits first
    assert eda.invalid_plate_examples(manifest).index.tolist() == ["TERRANO"]


def test_markdown_helpers():
    md = df_to_markdown(pd.DataFrame({"n": [1000, 2], "r": [0.5, float("nan")]}, index=["a", "b"]))
    assert "| a | 1,000 | 0.500 |" in md
    assert "| b | 2 | - |" in md
    assert pct(0.123) == "12.3%"


def test_review_backlog_counts_vehicles_and_frames(dataset):
    _, manifest = dataset
    backlog = eda.review_backlog(manifest)
    assert backlog.at["truck", "train_vehicles"] == 1
    assert backlog.at["total", "total_frames"] == 2  # review "c" + reject "d"
    assert backlog.at["total", "total_vehicles"] == 2


def test_review_backlog_empty_when_all_accepted(dataset):
    _, manifest = dataset
    assert eda.review_backlog(manifest.assign(tier="accept")).empty


def test_load_class_names_reads_subset_yaml(tmp_path):
    assert eda.load_class_names(tmp_path)[-1] == "plate"  # unified default
    (tmp_path / "dataset.yaml").write_text("names:\n  0: car\n  1: plate\n")
    assert eda.load_class_names(tmp_path) == ("car", "plate")
