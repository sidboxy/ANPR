import pytest

from anpr.data.plate_text import is_unreadable, is_valid_plate, normalize_plate, plate_state


def test_normalize():
    assert normalize_plate(" mh-01 de 2780 ") == "MH01DE2780"


@pytest.mark.parametrize(
    "plate",
    ["MH01DE2780", "KL54H369", "DL3CAY2231", "22BH1234AA", "TN 43 J 0158"],
)
def test_valid_plates(plate):
    assert is_valid_plate(plate)


@pytest.mark.parametrize(
    "plate",
    ["TERRANO", "blur", "KA42TC131011", "XX01AB1234", "KL01KLKL01", ""],
)
def test_invalid_plates(plate):
    assert not is_valid_plate(plate)


def test_unreadable_tokens():
    assert is_unreadable("blur")
    assert is_unreadable("Devanagri")
    assert not is_unreadable("MH01DE2780")


def test_plate_state():
    assert plate_state("MH01DE2780") == "MH"
    assert plate_state("22BH1234AA") == "BH"
    assert plate_state("CRETA") is None
