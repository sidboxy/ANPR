"""Build the keyboard-driven review page for the CarLongPlate pseudo-labels.

The page (``<data>/review.html``, opened locally in a browser) has three tabs:

* **Groups to check**: one card per proposed plate string with every crop that reads it.
  Fix the text if needed and press Enter to confirm the whole group; click a crop that shows a
  *different* plate to send it to the "Hard crops" tab.
* **Auto-accepted**: groups accepted automatically (scan them, click any wrong crop).
* **Hard crops**: crops with no plausible reading (rotated, blurred, occluded). Type the plate
  (autocomplete lists every known plate) and press Enter, Shift+Enter for unreadable, or Tab to
  skip. Skipped crops are left out of the dataset.

Progress is saved in the browser; "Download labels" writes ``ocr_review_labels.csv`` which
``apply_ocr_review.py`` merges.

Example:
    python scripts/make_ocr_review.py --data data/processed/ocr
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from anpr.recognition.metrics import closest
from anpr.recognition.pseudo_label import ACCEPTED

TEMPLATE = Path(__file__).with_name("ocr_review_template.html")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--data",
        type=Path,
        default=Path("data/processed/ocr"),
        help="OCR dataset folder with pseudo_labels.csv; review.html is written there.",
    )
    return p.parse_args()


def build_payload(manifest: pd.DataFrame, labels: pd.DataFrame) -> dict:
    """Group the pseudo-labelled crops into review cards (pure function, JSON-serialisable)."""
    df = labels.merge(manifest, on="crop_id", how="left")
    grouped = df["reason"].isin(["", "low_conf", "format_corrected", "single_view"])

    def crop(r) -> dict:
        return {
            "id": r.crop_id,
            "src": r.crop_path,
            "box": [r.box_x1, r.box_y1, r.box_x2, r.box_y2],
            "read": r.paddle_text,
            "conf": r.paddle_conf,
            "auto": r.status == ACCEPTED,
        }

    groups = []
    for text, g in df[grouped].groupby("proposed"):
        crops = [crop(r) for r in g.itertuples()]
        groups.append({"text": text, "auto": all(c["auto"] for c in crops), "crops": crops})
    groups.sort(key=lambda g: (g["auto"], -len(g["crops"]), g["text"]))
    # Most review crops are other views of an already confirmed plate: suggest the nearest one.
    confirmed = sorted(g["text"] for g in groups if g["auto"])
    for g in groups:
        if not g["auto"]:
            g["near"] = closest(g["text"], [c for c in confirmed if c != g["text"]], 2) or ""
    singles = [
        dict(crop(r), proposal=closest(r.proposed, confirmed, 2) or r.proposed)
        for r in df[~grouped].itertuples()
    ]
    return {"groups": groups, "singles": singles, "known": confirmed}


def main() -> None:  # noqa: D103 - CLI entry point documented in the module docstring
    args = parse_args()
    manifest = pd.read_csv(args.data / "manifest_crops.csv", keep_default_na=False)
    labels = pd.read_csv(args.data / "pseudo_labels.csv", keep_default_na=False)
    payload = build_payload(manifest, labels)
    html = TEMPLATE.read_text(encoding="utf-8").replace(
        "/*__DATA__*/null", json.dumps(payload, separators=(",", ":"))
    )
    out = args.data / "review.html"
    out.write_text(html, encoding="utf-8")
    to_check = [g for g in payload["groups"] if not g["auto"]]
    print(f"review page -> {out.resolve()}")
    print(
        f"  groups to check: {len(to_check)} ({sum(len(g['crops']) for g in to_check)} crops)\n"
        f"  auto-accepted groups: {len(payload['groups']) - len(to_check)}\n"
        f"  hard crops: {len(payload['singles'])}"
    )


if __name__ == "__main__":
    main()
