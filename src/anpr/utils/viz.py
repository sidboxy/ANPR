"""Drawing helpers for reviewing labels and predictions."""

from __future__ import annotations

from typing import Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np

from anpr.geometry import Box, FusedDetection

Color = Tuple[int, int, int]

PLATE_COLOR: Color = (0, 215, 255)  # amber
OWNER_COLOR: Color = (60, 200, 60)  # green
AGREED_COLOR: Color = (200, 160, 40)  # blue-ish
UNCERTAIN_COLOR: Color = (40, 40, 230)  # red
CAR_COLOR: Color = (224, 125, 37)  # blue (#257de0 in BGR)
PREDICTION_COLORS = {"car": CAR_COLOR, "plate": PLATE_COLOR}


def _put_label(img: np.ndarray, text: str, x: int, y: int, color: Color) -> None:
    scale = max(0.4, min(img.shape[:2]) / 900)
    thickness = max(1, int(round(scale * 2)))
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    y = max(y, th + base)
    cv2.rectangle(img, (x, y - th - base), (x + tw, y), color, -1)
    cv2.putText(img, text, (x, y - base), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness)


def _rect(img: np.ndarray, box: Box, color: Color) -> None:
    thickness = max(2, min(img.shape[:2]) // 300)
    p1, p2 = (int(box[0]), int(box[1])), (int(box[2]), int(box[3]))
    cv2.rectangle(img, p1, p2, color, thickness)


def draw_autolabel(
    image_bgr: np.ndarray,
    plates: Iterable[Tuple[Box, str]],
    vehicles: Sequence[FusedDetection],
    owner: Optional[FusedDetection],
    n_models: int,
    banner: str = "",
) -> np.ndarray:
    """Draw plates and fused vehicle boxes for human review.

    Colour code: green = plate owner, blue = vehicle confirmed by all models, red = vehicle
    found by only some models, amber = ground-truth plate.

    Returns:
        A new annotated image; the input is not modified.
    """
    img = image_bgr.copy()
    for v in vehicles:
        if v is owner:
            color = OWNER_COLOR
        elif v.n_sources >= n_models:
            color = AGREED_COLOR
        else:
            color = UNCERTAIN_COLOR
        _rect(img, v.box, color)
        labels = "/".join(sorted({m.label for m in v.members}))
        _put_label(
            img,
            f"{labels} {v.score:.2f} [{v.n_sources}/{n_models}]",
            int(v.box[0]),
            int(v.box[1]),
            color,
        )
    for box, text in plates:
        _rect(img, box, PLATE_COLOR)
        _put_label(img, text, int(box[0]), int(box[3]) + 4, PLATE_COLOR)
    if banner:
        _put_label(img, banner, 0, img.shape[0], (255, 255, 255))  # bottom-left, clear of boxes
    return img


def _fit(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Letterbox ``image`` into a ``width x height`` dark canvas, preserving aspect ratio."""
    canvas = np.full((height, width, 3), 32, dtype=np.uint8)
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    y0, x0 = (height - nh) // 2, (width - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def make_contact_sheet(
    images: Sequence[np.ndarray],
    header_lines: Sequence[str] = (),
    footer_lines: Sequence[str] = (),
    cols: int = 3,
    cell_size: Tuple[int, int] = (420, 300),
    line_height: int = 26,
) -> np.ndarray:
    """Tile images into a grid with text header and footer bands.

    Args:
        images: BGR images (any sizes); an empty sequence produces a placeholder cell.
        header_lines: Text lines drawn above the grid.
        footer_lines: Text lines drawn below the grid.
        cols: Maximum number of columns.
        cell_size: ``(width, height)`` of each grid cell.
        line_height: Pixel height of one text line.

    Returns:
        The contact sheet as a BGR image.
    """
    cw, ch = cell_size
    cells = [_fit(img, cw, ch) for img in images] or [np.full((ch, cw, 3), 32, np.uint8)]
    cols = max(1, min(cols, len(cells)))
    rows = -(-len(cells) // cols)
    cells += [np.full((ch, cw, 3), 32, np.uint8)] * (rows * cols - len(cells))
    grid = np.vstack([np.hstack(cells[r * cols : (r + 1) * cols]) for r in range(rows)])

    def band(lines: Sequence[str], color: Color) -> np.ndarray:
        out = np.full((line_height * len(lines) + 8 * bool(lines), grid.shape[1], 3), 16, np.uint8)
        for i, text in enumerate(lines):
            y = line_height * (i + 1)
            cv2.putText(
                out, text, (8, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA
            )
        return out

    return np.vstack(
        [band(header_lines, (255, 255, 255)), grid, band(footer_lines, (0, 215, 255))]
    )


def draw_predictions(
    image: np.ndarray,
    predictions: Iterable,
    class_names: Sequence[str],
    header: Optional[str] = None,
    show_scores: bool = True,
    inplace: bool = False,
) -> np.ndarray:
    """Draw detector predictions on ``image`` (on a copy unless ``inplace``).

    Args:
        image: BGR image.
        predictions: Objects with ``class_id``, ``score`` and pixel ``box`` (xyxy), e.g.
            :class:`anpr.detection.trained.Prediction`.
        class_names: Names indexed by class id.
        header: Optional text drawn in the top-left corner (model name, FPS, ...).
        show_scores: Append the confidence to each box label.
        inplace: Draw directly into ``image`` (e.g. a shared-memory frame) instead of a copy.

    Returns:
        The annotated image.
    """
    out = image if inplace else image.copy()
    for p in predictions:
        name = class_names[p.class_id] if 0 <= p.class_id < len(class_names) else str(p.class_id)
        color = PREDICTION_COLORS.get(name, UNCERTAIN_COLOR)
        _rect(out, p.box, color)
        label = f"{name} {p.score:.2f}" if show_scores else name
        _put_label(out, label, int(p.box[0]), int(p.box[1]), color)
    if header:
        _put_label(out, header, 0, 0, (255, 255, 255))
    return out


def draw_tracked(
    image: np.ndarray,
    cars: Iterable[Tuple[Box, str]],
    plates: Iterable[Tuple[Box, str]],
    header: Optional[str] = None,
    inplace: bool = False,
) -> np.ndarray:
    """Draw tracked cars and plates with text labels (car label above, plate label below).

    Args:
        image: BGR image.
        cars: ``(box, label)`` per car, e.g. ``("#12 GX15OGJ")`` (track id + voted plate).
        plates: ``(box, label)`` per plate, e.g. the reading of this frame.
        header: Optional text in the top-left corner.
        inplace: Draw into ``image`` instead of a copy.

    Returns:
        The annotated image.
    """
    out = image if inplace else image.copy()
    for box, label in cars:
        _rect(out, box, CAR_COLOR)
        if label:
            _put_label(out, label, int(box[0]), int(box[1]), CAR_COLOR)
    for box, label in plates:
        _rect(out, box, PLATE_COLOR)
        if label:
            scale = max(0.4, min(out.shape[:2]) / 900)
            h = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][1]
            _put_label(out, label, int(box[0]), int(box[3]) + h + 8, PLATE_COLOR)
    if header:
        _put_label(out, header, 0, 0, (255, 255, 255))
    return out
