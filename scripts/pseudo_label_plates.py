"""Pseudo-label pending plate crops with PaddleOCR + multi-view confirmation (Python 3.9 env).

Each pending crop of ``manifest_crops.csv`` (the CarLongPlate plates) is read by PaddleOCR's
text recogniser on the fixed evaluation crop. A reading is accepted when it is valid, confident
and confirmed by other crops of the same car (see :mod:`anpr.recognition.pseudo_label`);
everything else goes to review. ``--easyocr`` also records EasyOCR's reading as a second engine.

Example:
    python scripts/pseudo_label_plates.py --data data/processed/ocr

Output: ``<data>/pseudo_labels.csv`` with the raw readings, the proposed text and the status.
"""

from __future__ import annotations

import argparse
import string
import time
from pathlib import Path
from typing import Optional

import cv2
import pandas as pd
from tqdm import tqdm

from anpr.recognition.crops import crop_box, eval_crop
from anpr.recognition.pseudo_label import EngineReading, confirmed_counts, decide_label

ALLOWLIST = string.ascii_uppercase + string.digits + "-."


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--data",
        type=Path,
        default=Path("data/processed/ocr"),
        help="OCR dataset folder with manifest_crops.csv.",
    )
    p.add_argument(
        "--min-conf",
        type=float,
        default=0.9,
        help="Confidence a reading needs to count as confident.",
    )
    p.add_argument(
        "--min-support",
        type=int,
        default=2,
        help="Agreeing confident readings of other views that confirm a string.",
    )
    p.add_argument("--limit", type=int, default=None, help="Only label the first N crops")
    p.add_argument("--easyocr", action="store_true", help="Also read with EasyOCR (GPU)")
    p.add_argument(
        "--reuse",
        action="store_true",
        help="Re-decide from the readings saved in pseudo_labels.csv instead of running OCR",
    )
    return p.parse_args()


def saved_readings(path: Path, crop_ids) -> tuple:
    """Load the PaddleOCR / EasyOCR readings of a previous run, in ``crop_ids`` order."""
    old = pd.read_csv(path, keep_default_na=False).set_index("crop_id").loc[list(crop_ids)]
    paddle = [EngineReading(t, float(c)) for t, c in zip(old["paddle_text"], old["paddle_conf"])]
    easy = [
        EngineReading(t, float(c)) if c != "" else None
        for t, c in zip(old["easy_text"], old["easy_conf"])
    ]
    return paddle, easy


class Engines:
    """PaddleOCR text recogniser (CPU build) and, optionally, EasyOCR."""

    def __init__(self, easyocr: bool) -> None:
        from paddleocr import PaddleOCR

        self.paddle = PaddleOCR(use_angle_cls=False, lang="en", show_log=False)
        self.easy = None
        if easyocr:
            import easyocr as _easyocr

            self.easy = _easyocr.Reader(["en"], gpu=True, verbose=False)

    def read_paddle(self, crop) -> EngineReading:
        """Read a single-line crop with PaddleOCR's text recogniser."""
        result = self.paddle.ocr(crop, det=False, cls=False)
        text, conf = result[0][0] if result and result[0] else ("", 0.0)
        return EngineReading(text, float(conf))

    def read_easy(self, crop) -> Optional[EngineReading]:
        """Read a crop with EasyOCR (parts joined left to right), or None if disabled."""
        if self.easy is None:
            return None
        parts = self.easy.readtext(crop, detail=1, allowlist=ALLOWLIST)
        if not parts:
            return EngineReading("", 0.0)
        parts = sorted(parts, key=lambda p: min(pt[0] for pt in p[0]))
        return EngineReading("".join(p[1] for p in parts), min(float(p[2]) for p in parts))


def main() -> None:  # noqa: D103 - CLI entry point documented in the module docstring
    args = parse_args()
    manifest = pd.read_csv(args.data / "manifest_crops.csv", keep_default_na=False)
    pending = manifest[manifest["label_source"] == "pending"]
    if args.limit:
        pending = pending.head(args.limit)
    out = args.data / "pseudo_labels.csv"
    t0 = time.perf_counter()
    if args.reuse:
        paddle, easy = saved_readings(out, pending["crop_id"])
    else:
        engines = Engines(easyocr=args.easyocr)
        paddle, easy = [], []
        for row in tqdm(pending.to_dict("records"), desc="OCR"):
            context = cv2.imread(str(args.data / row["crop_path"]))
            crop = eval_crop(context, crop_box(row))
            paddle.append(engines.read_paddle(crop))
            easy.append(engines.read_easy(crop))
    regions = pending["region"].tolist()
    confirmed = confirmed_counts(paddle, regions, args.min_conf)

    rows = []
    for crop_id, region, p, e in zip(pending["crop_id"], regions, paddle, easy):
        d = decide_label(p, region, confirmed, e, args.min_conf, args.min_support)
        rows.append(
            {
                "crop_id": crop_id,
                "paddle_text": p.text,
                "paddle_conf": round(p.conf, 4),
                "easy_text": e.text if e else "",
                "easy_conf": round(e.conf, 4) if e else "",
                "support": confirmed.get(d.text, 0),
                "proposed": d.text,
                "status": d.status,
                "reason": d.reason,
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f"{len(df)} crops in {time.perf_counter() - t0:.0f} s -> {out}")
    print(df["status"].value_counts().to_string())
    print(df["reason"].value_counts().to_string())
    accepted = df[df["status"] == "accepted"]
    print(f"unique accepted plates: {accepted['proposed'].nunique()}")


if __name__ == "__main__":
    main()
