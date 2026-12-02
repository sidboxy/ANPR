import numpy as np
import pytest

from anpr.data.clean import CleanConfig, apply_mask, plan_cleaning

CAR, PLATE = 0, 1
MAIN = (CAR, 0.5, 0.5, 0.6, 0.6)  # x 0.2-0.8, y 0.2-0.8, area 0.36
PLATE_ROW = (PLATE, 0.5, 0.7, 0.1, 0.05)
OUTSIDE_SMALL = (CAR, 0.9, 0.1, 0.1, 0.1)  # fully outside the main box
INSIDE_SMALL = (CAR, 0.3, 0.3, 0.1, 0.1)  # fully inside the main box
BIG_SECOND = (CAR, 0.5, 0.5, 0.5, 0.5)  # area 0.25 >= 1/3 of 0.36


def test_outside_small_box_is_removed_and_masked():
    plan = plan_cleaning([MAIN, OUTSIDE_SMALL, PLATE_ROW], PLATE)
    assert plan.rows == [MAIN, PLATE_ROW]
    assert plan.removed == 1 and len(plan.mask_boxes) == 1


def test_inside_small_box_keeps_label_in_mask_mode():
    plan = plan_cleaning([MAIN, INSIDE_SMALL, PLATE_ROW], PLATE)
    assert INSIDE_SMALL in plan.rows
    assert plan.kept_inside == 1 and plan.removed == 0


def test_drop_mode_removes_without_masking():
    plan = plan_cleaning([MAIN, INSIDE_SMALL, PLATE_ROW], PLATE, CleanConfig(mode="drop"))
    assert plan.rows == [MAIN, PLATE_ROW]
    assert plan.mask_boxes == []


def test_large_secondary_and_keep_mode_untouched():
    rows = [MAIN, BIG_SECOND, OUTSIDE_SMALL, PLATE_ROW]
    assert BIG_SECOND in plan_cleaning(rows, PLATE).rows
    assert plan_cleaning(rows, PLATE, CleanConfig(mode="keep")).rows == rows


def test_no_owner_leaves_labels_unchanged():
    rows = [OUTSIDE_SMALL, (PLATE, 0.5, 0.95, 0.05, 0.02)]
    assert plan_cleaning(rows, PLATE).rows == rows


def test_invalid_mode():
    with pytest.raises(ValueError):
        CleanConfig(mode="erase")


def test_apply_mask_protects_main_box():
    image = np.zeros((10, 10, 3), np.uint8)
    out = apply_mask(image, [(0.0, 0.0, 0.5, 0.5)], [(0.3, 0.3, 1.0, 1.0)], fill=(9, 9, 9))
    assert (out[0, 0] == 9).all()  # painted
    assert (out[4, 4] == 0).all()  # inside protected main box
    assert (image == 0).all()  # input untouched


def test_inside_small_box_removed_when_inside_allowed():
    plan = plan_cleaning(
        [MAIN, INSIDE_SMALL, PLATE_ROW], PLATE, CleanConfig(max_inside_for_mask=1.0)
    )
    assert plan.rows == [MAIN, PLATE_ROW]
    assert plan.kept_inside == 0 and plan.removed == 1


def test_duplicate_of_main_is_removed_without_painting():
    duplicate = (CAR, 0.5, 0.5, 0.58, 0.6)  # IoU ~0.97 with MAIN
    plan = plan_cleaning([duplicate, MAIN, PLATE_ROW], PLATE)
    assert len([r for r in plan.rows if r[0] == CAR]) == 1
    assert plan.duplicates == 1 and plan.mask_boxes == []


def test_overlapping_but_distinct_large_car_is_kept():
    neighbour = (CAR, 0.9, 0.5, 0.6, 0.6)  # same size, IoU ~0.14 with MAIN
    plan = plan_cleaning([MAIN, neighbour, PLATE_ROW], PLATE)
    assert neighbour in plan.rows and plan.duplicates == 0
