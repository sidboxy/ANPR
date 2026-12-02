import pytest

from anpr.data.autolabel_pipeline import make_image_id, reconcile_plate_boxes
from anpr.data.voc import find_image_for, find_unannotated_images, iter_voc_dataset, parse_voc
from anpr.data.yolo_io import read_yolo_labels, write_yolo_labels

VOC = """<annotation>
  <filename>{fname}</filename>
  <size><width>200</width><height>100</height><depth>3</depth></size>
  <object><name>MH01DE2780</name>
    <bndbox><xmin>10</xmin><ymin>20</ymin><xmax>60</xmax><ymax>40</ymax></bndbox>
  </object>
</annotation>"""


@pytest.fixture
def voc_dir(tmp_path):
    sub = tmp_path / "google_images"
    sub.mkdir()
    (sub / "car.jpg.xml").write_text(VOC.format(fname="car.jpg.jpeg"))
    (sub / "car.jpg.jpeg").write_bytes(b"fake")
    (sub / "orphan.png").write_bytes(b"fake")
    return tmp_path


def test_parse_voc(voc_dir):
    rec = parse_voc(voc_dir / "google_images" / "car.jpg.xml")
    assert (rec.width, rec.height) == (200, 100)
    assert rec.plates[0].text == "MH01DE2780"
    assert rec.plates[0].box == (10, 20, 60, 40)


def test_parse_voc_rejects_missing_box(tmp_path):
    bad = tmp_path / "bad.xml"
    bad.write_text("<annotation><object><name>X</name></object></annotation>")
    with pytest.raises(ValueError):
        parse_voc(bad)


def test_double_extension_pairing_and_orphans(voc_dir):
    xml = voc_dir / "google_images" / "car.jpg.xml"
    assert find_image_for(xml).name == "car.jpg.jpeg"
    records = list(iter_voc_dataset(voc_dir))
    assert len(records) == 1 and records[0].image_path is not None
    assert [p.name for p in find_unannotated_images(voc_dir)] == ["orphan.png"]


def test_make_image_id(tmp_path):
    path = tmp_path / "State-wise_OLX" / "AN" / "AN1.jpg"
    assert make_image_id(path, tmp_path) == "State-wise_OLX__AN__AN1"


class TestReconcile:
    def test_same_size(self):
        boxes, flags = reconcile_plate_boxes((200, 100), (200, 100), [(10, 20, 60, 40)])
        assert boxes == [(10, 20, 60, 40)] and flags == []

    def test_rescaled(self):
        boxes, flags = reconcile_plate_boxes((200, 100), (400, 200), [(10, 20, 60, 40)])
        assert boxes == [(20, 40, 120, 80)] and flags == ["voc_size_rescaled"]

    def test_rotation_suspect(self):
        _, flags = reconcile_plate_boxes((200, 100), (100, 200), [(10, 20, 60, 40)])
        assert flags == ["exif_rotation_suspect"]

    def test_missing_size_and_invalid_box(self):
        _, flags = reconcile_plate_boxes((0, 0), (100, 100), [(150, 150, 160, 160)])
        assert flags == ["voc_size_missing", "invalid_plate_box"]


def test_yolo_roundtrip(tmp_path):
    path = tmp_path / "labels" / "x.txt"
    n = write_yolo_labels(path, [(0, (0, 0, 100, 50)), (5, (10, 10, 10, 20))], 200, 100)
    assert n == 1  # zero-width box skipped
    rows = read_yolo_labels(path)
    assert rows[0][0] == 0
    assert rows[0][1:] == pytest.approx((0.25, 0.25, 0.5, 0.5))
