import numpy as np
import pandas as pd
import pytest

from anpr.data.plate_text import correct_vn_plate, is_valid_plate_for, is_valid_vn_plate
from anpr.recognition.crops import (
    eval_crop,
    extract_context_crop,
    pad_box,
    read_roboflow_csv,
)
from anpr.recognition.dataset import assign_text_splits, merge_review, move_text_leaks_to_test
from anpr.recognition.metrics import closest, edit_distance, score
from anpr.recognition.pseudo_label import (
    ACCEPTED,
    REVIEW,
    EngineReading,
    confirmed_counts,
    decide_label,
)

# --- plate formats -------------------------------------------------------------------------


@pytest.mark.parametrize("plate", ["51A-691.72", "50LD-044.11", "59-B1 378.58", "30N-4616"])
def test_valid_vn_plates(plate):
    assert is_valid_vn_plate(plate)


@pytest.mark.parametrize("plate", ["516-495.39", "G51332", "", "MH01DE2780", "51A123"])
def test_invalid_vn_plates(plate):
    assert not is_valid_vn_plate(plate)


def test_correct_vn_plate_fixes_series_and_province_only():
    assert correct_vn_plate("516-495.39") == "51G49539"  # G read as 6
    assert correct_vn_plate("514-012.04") == "51A01204"  # A read as 4
    assert correct_vn_plate("S1F-222.61") == "51F22261"  # 5 read as S in the province code
    assert correct_vn_plate("51F-222.61") == "51F22261"  # already valid: unchanged
    assert correct_vn_plate("5") == "5"


def test_region_dispatch():
    assert is_valid_plate_for("MH01DE2780", "IN") and is_valid_plate_for("51A69172", "VN")
    with pytest.raises(ValueError):
        is_valid_plate_for("X", "UK")


# --- crops ---------------------------------------------------------------------------------


def test_pad_box_clips_to_image():
    assert pad_box((0, 0, 100, 20), 0.5, 120, 25) == (0, 0, 120, 25)


def test_context_crop_keeps_box_and_downscales_large_plates():
    image = np.zeros((1000, 2000, 3), np.uint8)
    image[400:500, 500:1300] = 255  # an 800 px wide "plate"
    crop = extract_context_crop(image, (500, 400, 1300, 500), pad=0.25, max_plate_width=400)
    assert crop.scale == 0.5
    x1, y1, x2, y2 = crop.box
    assert x2 - x1 == pytest.approx(400) and y2 - y1 == pytest.approx(50)
    tight = eval_crop(crop.image, crop.box, pad=0.0)
    assert tight.mean() > 250  # the evaluation crop is the plate itself


def test_context_crop_rejects_empty_box():
    with pytest.raises(ValueError):
        extract_context_crop(np.zeros((10, 10, 3), np.uint8), (20, 20, 30, 30))


def test_read_roboflow_csv_skips_blank_rows(tmp_path):
    path = tmp_path / "_annotations.csv"
    path.write_text(
        "filename,width,height,class,xmin,ymin,xmax,ymax\n"
        "a.jpg,10,10,License_Plate,1,2,3,4\n"
        ",,,,,,,\n"
        "a.jpg,10,10,License_Plate,5,6,7,8\n"
    )
    assert read_roboflow_csv(path) == {"a.jpg": [(1.0, 2.0, 3.0, 4.0), (5.0, 6.0, 7.0, 8.0)]}


# --- pseudo-labels -------------------------------------------------------------------------


def _counts(*texts):
    return confirmed_counts([EngineReading(t, 0.95) for t in texts], ["VN"] * len(texts))


def test_confident_reading_confirmed_by_another_view_is_accepted():
    confirmed = _counts("51A-691.72", "51A69172")
    assert decide_label(EngineReading("51A-691.72", 0.95), "VN", confirmed) == (
        decide_label(EngineReading("51A69172", 0.99), "VN", confirmed)
    )
    assert decide_label(EngineReading("51A69172", 0.95), "VN", confirmed).status == ACCEPTED


def test_single_view_and_low_conf_go_to_review():
    confirmed = _counts("51A69172")
    single = decide_label(EngineReading("51A69172", 0.95), "VN", confirmed)
    assert (single.status, single.reason) == (REVIEW, "single_view")
    low = decide_label(EngineReading("51F11111", 0.5), "VN", confirmed)
    assert (low.status, low.reason) == (REVIEW, "low_conf")


def test_low_conf_or_corrected_reading_of_a_confirmed_plate_is_accepted():
    confirmed = _counts("51G49539", "51G49539")
    assert decide_label(EngineReading("51G49539", 0.4), "VN", confirmed).status == ACCEPTED
    fixed = decide_label(EngineReading("516-495.39", 0.9), "VN", confirmed)
    assert (fixed.text, fixed.status) == ("51G49539", ACCEPTED)


def test_corrected_reading_without_support_is_reviewed():
    d = decide_label(EngineReading("516-495.39", 0.99), "VN", _counts())
    assert (d.text, d.status, d.reason) == ("51G49539", REVIEW, "format_corrected")


def test_unusable_readings_are_reviewed():
    assert decide_label(EngineReading("", 0.0), "VN", {}).reason == "no_reading"
    assert decide_label(EngineReading("G51332", 0.9), "VN", {}).reason == "invalid_format"


def test_second_engine_agreement_accepts():
    d = decide_label(EngineReading("51A69172", 0.95), "VN", {}, EngineReading("51A-691.72", 0.6))
    assert d.status == ACCEPTED


def test_confirmed_counts_ignores_corrected_and_low_conf_readings():
    readings = [EngineReading("516-495.39", 0.99), EngineReading("51G49539", 0.5)]
    assert confirmed_counts(readings, ["VN", "VN"]) == {}


# --- metrics -------------------------------------------------------------------------------


def test_edit_distance():
    assert edit_distance("", "ABC") == 3
    assert edit_distance("51G37307", "51G37307") == 0
    assert edit_distance("KITTEN", "SITTING") == 3


def test_closest_respects_max_distance():
    assert closest("1F04275", ["51F04275", "51A01204"], 2) == "51F04275"
    assert closest("XXXXXXX", ["51F04275"], 2) is None


def test_score():
    s = score(["51A69172", "51A6917", ""], ["51A69172", "51A69172", "AB"])
    assert s.n == 3 and s.exact == pytest.approx(1 / 3)
    assert s.cer == pytest.approx((0 + 1 + 2) / 18)
    with pytest.raises(ValueError):
        score(["A"], [])


# --- final dataset -------------------------------------------------------------------------


def _manifest():
    return pd.DataFrame(
        {
            "crop_id": ["n0", "c0", "c1", "c2", "c3", "c4"],
            "source": ["np1", "carlong", "carlong", "carlong", "carlong", "carlong"],
            "text": ["MH01DE2780", "", "", "", "", ""],
            "label_source": ["human"] + ["pending"] * 5,
            "split": ["train"] + [""] * 5,
        }
    )


def test_merge_review_applies_decisions_and_drops_the_rest():
    pseudo = pd.DataFrame(
        {
            "crop_id": ["c0", "c1", "c2", "c3", "c4"],
            "status": ["accepted", "accepted", "review", "review", "review"],
            "proposed": ["51A69172", "51A69172", "51G49539", "X", ""],
        }
    )
    review = pd.DataFrame(
        {
            "crop_id": ["c1", "c2", "c3"],
            "text": ["51A69172", "51G49539", ""],
            "decision": ["confirmed", "confirmed", "unreadable"],
        }
    )
    merged, outcomes = merge_review(_manifest(), pseudo, review)
    got = dict(zip(merged["crop_id"], zip(merged["text"], merged["label_source"])))
    assert got == {
        "n0": ("MH01DE2780", "human"),
        "c0": ("51A69172", "pseudo_confirmed"),  # accepted, not in the export
        "c1": ("51A69172", "reviewed"),
        "c2": ("51G49539", "reviewed"),
    }
    assert outcomes == {"auto": 1, "confirmed": 2, "unreadable": 1, "pending": 1}


def test_text_splits_keep_groups_and_unverified_out_of_test():
    texts = [f"51A{i:05d}" for i in range(40)]
    df = pd.DataFrame(
        {
            "crop_id": [f"c{i}" for i in range(80)],
            "source": "carlong",
            "text": texts * 2,
            "label_source": ["reviewed"] * 40 + ["reviewed"] * 20 + ["pseudo_confirmed"] * 20,
            "split": "",
        }
    )
    out = assign_text_splits(df, "carlong")
    assert out.groupby("text")["split"].nunique().max() == 1  # a plate never spans splits
    unverified = set(texts[20:])
    assert not (out["text"].isin(unverified) & (out["split"] == "test")).any()
    assert set(out["split"]) == {"train", "val", "test"}


def test_move_text_leaks_to_test():
    df = pd.DataFrame(
        {
            "source": ["np1"] * 3,
            "text": ["A", "A", "B"],
            "split": ["test", "train", "train"],
        }
    )
    out, leaks = move_text_leaks_to_test(df, "np1")
    assert leaks == ["A"] and out["split"].tolist() == ["test", "test", "train"]


def test_text_splits_balance_unique_plates():
    # one car photographed 50 times, 19 cars photographed once
    texts = ["51A00000"] * 50 + [f"51A{i:05d}" for i in range(1, 20)]
    df = pd.DataFrame(
        {
            "crop_id": [f"c{i}" for i in range(len(texts))],
            "source": "carlong",
            "text": texts,
            "label_source": "reviewed",
            "split": "",
        }
    )
    plates = assign_text_splits(df, "carlong").drop_duplicates("text")["split"].value_counts()
    assert plates["train"] == 14 and plates["val"] == 3 and plates["test"] == 3
    with pytest.raises(ValueError):
        assign_text_splits(df, "carlong", balance="images")


def test_near_duplicate_texts_and_corrections():
    from anpr.recognition.dataset import apply_corrections, near_duplicate_texts

    texts = ["51F59011", "51F59017", "51F5901", "51G25181", "30N4616"]
    assert near_duplicate_texts(texts) == [
        ("51F5901", "51F59011"),
        ("51F5901", "51F59017"),
        ("51F59011", "51F59017"),
    ]
    df = pd.DataFrame({"source": ["carlong"] * 3 + ["np1"], "text": texts[:3] + ["51F59017"]})
    fixes = pd.DataFrame(
        {
            "source": ["carlong", "carlong"],
            "old_text": ["51F59017", "51F5901"],
            "new_text": ["51F59011", ""],
        }
    )
    out, changed = apply_corrections(df, fixes)
    assert changed == 2
    assert out["text"].tolist() == ["51F59011", "51F59011", "51F59017"]  # np1 row untouched
