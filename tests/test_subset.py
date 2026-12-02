import pandas as pd
import pytest

from anpr.classes import CLASS_TO_ID
from anpr.data import analysis as eda
from anpr.data.subset import build_class_subset, remap_rows, select_owner_class

CAR, TRUCK, PLATE = CLASS_TO_ID["car"], CLASS_TO_ID["truck"], CLASS_TO_ID["plate"]


def test_remap_rows_reindexes_and_reports_removed():
    rows = [(CAR, 0.5, 0.5, 0.8, 0.8), (TRUCK, 0.1, 0.1, 0.1, 0.1), (PLATE, 0.5, 0.7, 0.1, 0.05)]
    kept, removed = remap_rows(rows, {CAR: 0, PLATE: 1})
    assert [r[0] for r in kept] == [0, 1]
    assert kept[1][1:] == rows[2][1:]
    assert removed == [TRUCK]


@pytest.fixture
def master(tmp_path):
    src = tmp_path / "master"
    (src / "images").mkdir(parents=True)
    (src / "labels").mkdir()
    rows = []
    for image_id, owner, tier, split in [
        ("a", "car", "accept", "train"),
        ("b", "car", "review", "test"),
        ("c", "truck", "accept", "val"),
        ("d", "", "reject", "excluded"),
    ]:
        (src / "images" / f"{image_id}.jpg").write_bytes(b"jpg")
        owner_id = TRUCK if owner == "truck" else CAR
        (src / "labels" / f"{image_id}.txt").write_text(
            f"{owner_id} 0.5 0.5 0.8 0.8\n{TRUCK} 0.95 0.1 0.05 0.1\n{PLATE} 0.5 0.7 0.1 0.05\n"
        )
        rows.append(
            {
                "image_id": image_id,
                "source": "video_images",
                "split": split,
                "width": 640,
                "height": 480,
                "tier": tier,
                "owner_class": owner,
                "owner_score": 0.9,
                "plate_text": f"MH01AB000{len(rows)}",
                "plate_text_raw": f"MH01AB000{len(rows)}",
                "plate_valid": True,
                "plate_unreadable": False,
                "plate_state": "MH",
                "reasons": "",
            }
        )
    return src, pd.DataFrame(rows)


def test_select_owner_class(master):
    _, manifest = master
    assert select_owner_class(manifest, "car", ["accept"])["image_id"].tolist() == ["a"]


def test_build_class_subset(master, tmp_path):
    src, manifest = master
    out = tmp_path / "car"
    subset, stats = build_class_subset(src, out, manifest)
    assert subset["image_id"].tolist() == ["a", "b"]
    assert stats.images == {"accept": 1, "review": 1}
    assert stats.excluded_owner_classes == {"truck": 1}
    assert stats.kept_boxes == {"car": 2, "plate": 2}
    assert stats.removed_boxes == {"truck": 2}
    assert (out / "labels" / "a.txt").read_text().splitlines()[1].startswith("1 ")
    assert "b.jpg" in (out / "splits" / "test.txt").read_text()
    assert (out / "splits" / "val.txt").read_text().strip() == ""
    assert eda.load_class_names(out) == ("car", "plate")
    objects = eda.load_objects(out, eda.load_manifest(out), class_names=("car", "plate"))
    assert objects["is_owner"].sum() == 2  # owner found with the re-indexed plate id
    # rebuilding is idempotent and never touches the master
    build_class_subset(src, out, manifest)
    assert (src / "labels" / "a.txt").read_text().startswith(f"{CAR} ")


def test_build_class_subset_refuses_in_place(master):
    src, manifest = master
    with pytest.raises(ValueError):
        build_class_subset(src, src, manifest)
