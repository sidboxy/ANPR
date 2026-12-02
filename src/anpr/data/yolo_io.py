"""Reading and writing YOLO-format label files and dataset YAMLs."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import yaml

from anpr.geometry import Box, to_yolo

YoloRow = Tuple[int, float, float, float, float]


def write_yolo_labels(
    path: Path, objects: Iterable[Tuple[int, Box]], width: int, height: int
) -> int:
    """Write ``(class_id, pixel_box)`` pairs as a YOLO label file.

    Boxes that become empty after clipping to the image are skipped.

    Returns:
        Number of rows written.
    """
    rows = []
    for class_id, box in objects:
        cx, cy, w, h = to_yolo(box, width, height)
        if w > 0 and h > 0:
            rows.append(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
    return len(rows)


def read_yolo_labels(path: Path) -> List[YoloRow]:
    """Read a YOLO label file into ``(class_id, cx, cy, w, h)`` tuples."""
    rows: List[YoloRow] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 5:
            rows.append((int(parts[0]), *(float(p) for p in parts[1:])))  # type: ignore[arg-type]
    return rows


def format_yolo_rows(rows: Iterable[YoloRow]) -> str:
    """Serialise YOLO rows back to label-file text."""
    lines = [f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for c, cx, cy, w, h in rows]
    return "\n".join(lines) + ("\n" if lines else "")


def yolo_to_xyxy(row: YoloRow) -> Box:
    """Convert a YOLO row to a normalised ``(x1, y1, x2, y2)`` box (class id dropped)."""
    _, cx, cy, w, h = row
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def write_split_lists(splits_dir: Path, split_to_images: Dict[str, Sequence[Path]]) -> None:
    """Write one ``<split>.txt`` file of absolute image paths per split.

    Absolute paths are used because Ultralytics resolves ``./`` entries relative to the list
    file itself, which is easy to get wrong.
    """
    splits_dir = Path(splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)
    for name, images in split_to_images.items():
        lines = [Path(p).resolve().as_posix() for p in images]
        (splits_dir / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_dataset_yaml(
    path: Path, root: Path, splits: Dict[str, str], class_names: Sequence[str]
) -> None:
    """Write an Ultralytics dataset YAML.

    Args:
        path: Output YAML path.
        root: Dataset root directory (``path:`` key).
        splits: Split name (``train``/``val``/``test``) -> list file or directory, relative
            to ``root``.
        class_names: Ordered class names.
    """
    content = {
        "path": str(Path(root).resolve()).replace("\\", "/"),
        **splits,
        "names": dict(enumerate(class_names)),
    }
    Path(path).write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
