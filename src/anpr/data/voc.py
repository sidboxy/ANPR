"""Parsing of Pascal-VOC XML plate annotations and pairing with their images.

In the NP_1 dataset each ``<object><name>`` holds the *plate text* rather than a class name,
so every object is a licence plate whose transcription is the object name.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

from anpr.geometry import Box

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})


@dataclass(frozen=True)
class PlateAnnotation:
    """One annotated plate: its raw transcription and pixel box."""

    text: str
    box: Box


@dataclass(frozen=True)
class VocRecord:
    """One annotation file and the image it describes.

    Attributes:
        xml_path: Path to the VOC XML file.
        image_path: Matching image file, or None if no image was found.
        width: Image width stored in the XML (may be 0 or stale).
        height: Image height stored in the XML (may be 0 or stale).
        plates: The annotated plates.
    """

    xml_path: Path
    image_path: Optional[Path]
    width: int
    height: int
    plates: Tuple[PlateAnnotation, ...]


def _int_or_zero(text: Optional[str]) -> int:
    try:
        return int(float(text)) if text else 0
    except ValueError:
        return 0


def parse_voc(xml_path: Path) -> VocRecord:
    """Parse a VOC XML file into a :class:`VocRecord` (``image_path`` left as None).

    Raises:
        ValueError: If the XML is malformed or an object lacks a complete bounding box.
    """
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError as exc:
        raise ValueError(f"Malformed XML: {xml_path}") from exc

    plates: List[PlateAnnotation] = []
    for obj in root.findall("object"):
        bnd = obj.find("bndbox")
        coords = [
            bnd.findtext(k) if bnd is not None else None for k in ("xmin", "ymin", "xmax", "ymax")
        ]
        if any(c is None for c in coords):
            raise ValueError(f"Object without complete bndbox in {xml_path}")
        x1, y1, x2, y2 = (float(c) for c in coords)
        plates.append(
            PlateAnnotation(text=(obj.findtext("name") or "").strip(), box=(x1, y1, x2, y2))
        )

    return VocRecord(
        xml_path=Path(xml_path),
        image_path=None,
        width=_int_or_zero(root.findtext("size/width")),
        height=_int_or_zero(root.findtext("size/height")),
        plates=tuple(plates),
    )


def find_image_for(xml_path: Path) -> Optional[Path]:
    """Find the image next to ``xml_path`` that shares its stem (case-insensitive extension).

    Handles double extensions such as ``foo.jpg.jpeg`` paired with ``foo.jpg.xml``.
    """
    xml_path = Path(xml_path)
    for candidate in sorted(xml_path.parent.glob(f"{xml_path.stem}.*")):
        if candidate.suffix.lower() in IMAGE_EXTENSIONS:
            return candidate
    return None


def iter_voc_dataset(root: Path) -> Iterator[VocRecord]:
    """Yield a :class:`VocRecord` (with ``image_path`` resolved) for every XML under ``root``."""
    for xml_path in sorted(Path(root).rglob("*.xml")):
        record = parse_voc(xml_path)
        yield VocRecord(
            xml_path=record.xml_path,
            image_path=find_image_for(xml_path),
            width=record.width,
            height=record.height,
            plates=record.plates,
        )


def find_unannotated_images(root: Path) -> List[Path]:
    """Return images under ``root`` that have no XML file with the same stem next to them."""
    return sorted(
        p
        for p in Path(root).rglob("*")
        if p.suffix.lower() in IMAGE_EXTENSIONS and not p.with_name(f"{p.stem}.xml").exists()
    )
