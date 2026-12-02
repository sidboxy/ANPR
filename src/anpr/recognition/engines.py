"""Off-the-shelf OCR engines (zero-shot baselines) behind one recogniser interface.

Every recogniser maps a list of BGR plate crops to :class:`EngineReading` objects (raw text and
a confidence). Engines that detect text lines first may return several pieces per crop (e.g.
the two rows of a square plate); :func:`join_lines` orders them top-to-bottom, left-to-right.

The engines are imported lazily: PaddleOCR and EasyOCR live in the Python 3.9 environment,
the trained models in the Python 3.12 one.
"""

from __future__ import annotations

import string
from typing import List, Protocol, Sequence, Tuple

import numpy as np

from anpr.recognition.pseudo_label import EngineReading

#: Characters a plate can contain, plus the separators engines like to read.
PLATE_ALLOWLIST = string.ascii_uppercase + string.digits + "-. "

#: A detected text piece: polygon points, text, confidence.
Piece = Tuple[Sequence[Sequence[float]], str, float]


class PlateRecognizer(Protocol):
    """Anything that reads plate text from crops."""

    name: str

    def recognize(self, crops: Sequence[np.ndarray]) -> List[EngineReading]:
        """Read one plate per crop."""


def join_lines(pieces: Sequence[Piece], row_tol: float = 0.5) -> EngineReading:
    """Concatenate detected text pieces in reading order (rows top-down, then left-right).

    A piece starts a new row when its vertical centre is more than ``row_tol`` x the median
    piece height below the current row's centre. The confidence is the minimum over pieces.

    Example:
        >>> top = ([[0, 0], [50, 0], [50, 20], [0, 20]], "MH01", 0.9)
        >>> bottom = ([[0, 25], [60, 25], [60, 45], [0, 45]], "BU1852", 0.8)
        >>> join_lines([bottom, top])
        EngineReading(text='MH01BU1852', conf=0.8)
    """
    if not pieces:
        return EngineReading("", 0.0)
    boxes = []
    for pts, text, conf in pieces:
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        boxes.append((min(xs), (min(ys) + max(ys)) / 2, max(ys) - min(ys), text, float(conf)))
    tol = row_tol * float(np.median([b[2] for b in boxes]))
    rows: List[list] = []
    for b in sorted(boxes, key=lambda b: b[1]):
        if rows and b[1] - rows[-1][0][1] <= tol:
            rows[-1].append(b)
        else:
            rows.append([b])
    ordered = [b for row in rows for b in sorted(row, key=lambda b: b[0])]
    return EngineReading("".join(b[3] for b in ordered), min(b[4] for b in ordered))


class PaddleOcrRecognizer:
    """PaddleOCR (PP-OCRv4 English) as a zero-shot plate reader.

    Args:
        detect: If True run PaddleOCR's text detector first (handles two-row plates), else
            feed the whole crop to the line recogniser.
        use_gpu: Run on the GPU (needs the ``paddlepaddle-gpu`` build).
    """

    def __init__(self, detect: bool = False, use_gpu: bool = False) -> None:
        from paddleocr import PaddleOCR

        self.detect = detect
        self.name = "PaddleOCR (det+rec)" if detect else "PaddleOCR (rec)"
        self._ocr = PaddleOCR(use_angle_cls=False, lang="en", show_log=False, use_gpu=use_gpu)

    def _read(self, crop: np.ndarray) -> EngineReading:
        if not self.detect:
            result = self._ocr.ocr(crop, det=False, cls=False)
            text, conf = result[0][0] if result and result[0] else ("", 0.0)
            return EngineReading(text, float(conf))
        result = self._ocr.ocr(crop, det=True, cls=False)
        lines = result[0] if result and result[0] else []
        return join_lines([(pts, tc[0], tc[1]) for pts, tc in lines])

    def recognize(self, crops: Sequence[np.ndarray]) -> List[EngineReading]:
        """Read one plate per crop (PaddleOCR processes crops one by one)."""
        return [self._read(c) for c in crops]


class EasyOcrRecognizer:
    """EasyOCR (CRAFT detector + CRNN recogniser) as a zero-shot plate reader."""

    def __init__(self, gpu: bool = True) -> None:
        import easyocr

        self.name = "EasyOCR"
        self._reader = easyocr.Reader(["en"], gpu=gpu, verbose=False)

    def recognize(self, crops: Sequence[np.ndarray]) -> List[EngineReading]:
        """Read one plate per crop, joining detected pieces in reading order."""
        return [
            join_lines(self._reader.readtext(c, detail=1, allowlist=PLATE_ALLOWLIST))
            for c in crops
        ]
