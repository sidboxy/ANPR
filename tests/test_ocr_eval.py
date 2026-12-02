import json

import numpy as np
import pandas as pd
import pytest

from anpr.data.plate_text import extract_plate
from anpr.recognition.engines import join_lines
from anpr.recognition.evaluation import (
    add_postprocessed,
    failure_gallery,
    score_predictions,
    update_summary,
    write_report,
)


def _piece(x, y, w, h, text, conf=0.9):
    return ([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], text, conf)


def test_join_lines_orders_rows_then_columns():
    pieces = [_piece(40, 30, 50, 20, "1852"), _piece(0, 30, 35, 20, "BU", 0.7)]
    pieces += [_piece(30, 0, 20, 20, "01"), _piece(0, 2, 25, 20, "MH")]
    r = join_lines(pieces)
    assert r.text == "MH01BU1852" and r.conf == pytest.approx(0.7)


def test_join_lines_empty():
    assert join_lines([]).text == ""


@pytest.mark.parametrize(
    "reading, region, expected",
    [
        ("MH01AL9693AUTOHANGAR", "IN", "MH01AL9693"),  # dealer name after the plate
        ("HR99HATEMP4575", "IN", "HR99HA4575"),  # temporary-plate overlay word removed
        ("ZZZZMP4575ZZZZZ", "IN", "ZZZZMP4575ZZZZZ"),  # too-short piece is not extracted
        ("DL6CAB123X", "IN", "DL6CAB123X"),  # short non-standard plate is not cut
        ("516-495.39", "VN", "51G49539"),  # format correction
        ("XX51A69172YY", "VN", "51A69172"),
    ],
)
def test_extract_plate(reading, region, expected):
    assert extract_plate(reading, region) == expected


def _predictions():
    return pd.DataFrame(
        {
            "source": ["np1", "np1", "carlong"],
            "region": ["IN", "IN", "VN"],
            "text": ["MH01AL9693", "KA19TR02", "51G49539"],
            "pred": ["MH01AL9693AUTOHANGAR", "KA19TR0", "51649539"],
            "box_x1": [0, 0, 0],
            "box_y1": [0, 0, 0],
            "box_x2": [100, 100, 100],
            "box_y2": [20, 60, 25],
        }
    )


def test_score_predictions_slices_and_postprocessing():
    df = add_postprocessed(_predictions())
    r = score_predictions(df)
    assert set(r) == {"all", "np1", "carlong", "tall"}
    assert r["all"]["raw"]["exact"] == 0.0
    assert r["all"]["format"]["exact"] == pytest.approx(2 / 3)
    assert r["tall"]["format"]["n"] == 1  # the 60/100 crop
    assert r["carlong"]["format"]["exact"] == 1.0


def test_report_and_summary(tmp_path):
    df = add_postprocessed(_predictions())
    run = write_report(
        tmp_path, "My Model (v1)", df, score_predictions(df), {"split": "test", "ms_per_crop": 2.5}
    )
    assert run.name == "my_model__v1"
    assert json.loads((run / "metrics.json").read_text())["model"] == "My Model (v1)"
    summary = update_summary(tmp_path).read_text()
    assert "| My Model (v1) | test |" in summary and "| 2.5 |" in summary


def test_failure_gallery_writes_image(tmp_path):
    df = add_postprocessed(_predictions())
    crops = [np.full((20, 100, 3), 128, np.uint8)] * 3
    path = failure_gallery(df, crops, tmp_path / "f.jpg")
    assert path.exists()
