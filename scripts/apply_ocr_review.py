"""Merge the review into the OCR dataset and split CarLongPlate by plate text.

Example:
    python scripts/apply_ocr_review.py  # default review: data/review/ocr_review_labels.csv

Audited label fixes from ``data/review/label_corrections.csv`` are applied before splitting
(near-duplicate plate strings are listed in the summary for that audit).

Outputs (in --data):
    manifest_ocr.csv           final dataset: one row per labelled crop, with split
    ocr_dataset_summary.json   crops / unique plates per source and split, review outcomes
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from anpr.data.plate_text import is_valid_plate_for
from anpr.recognition.dataset import (
    apply_corrections,
    assign_text_splits,
    merge_review,
    move_text_leaks_to_test,
    near_duplicate_texts,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--data",
        type=Path,
        default=Path("data/processed/ocr"),
        help="OCR dataset folder holding manifest_crops.csv and pseudo_labels.csv.",
    )
    p.add_argument(
        "--review",
        type=Path,
        default=Path("data/review/ocr_review_labels.csv"),
        help="Labels downloaded from the review page (ocr_review_labels.csv).",
    )
    p.add_argument(
        "--corrections",
        type=Path,
        default=Path("data/review/label_corrections.csv"),
        help="Audited label fixes (source, old_text, new_text; empty new_text drops)",
    )
    p.add_argument(
        "--seed", type=int, default=42, help="Random seed of the grouped CarLongPlate split."
    )
    return p.parse_args()


def main() -> None:  # noqa: D103 - CLI entry point documented in the module docstring
    args = parse_args()
    read = lambda p: pd.read_csv(p, keep_default_na=False, dtype=str)  # noqa: E731
    manifest = read(args.data / "manifest_crops.csv")
    merged, outcomes = merge_review(
        manifest, read(args.data / "pseudo_labels.csv"), read(args.review)
    )
    corrected = 0
    if args.corrections.exists():
        merged, corrected = apply_corrections(merged, read(args.corrections))
    final = assign_text_splits(merged, "carlong", seed=args.seed)
    final, moved = move_text_leaks_to_test(final, "np1")

    leaks = set(final.loc[final.split == "test", "text"]) & set(
        final.loc[final.split != "test", "text"]
    )
    invalid = final[[not is_valid_plate_for(t, r) for t, r in zip(final["text"], final["region"])]]
    final.to_csv(args.data / "manifest_ocr.csv", index=False)

    by = final.groupby(["source", "split"])
    summary = {
        "crops": {f"{s}/{p}": int(n) for (s, p), n in by.size().items()},
        "unique_plates": {f"{s}/{p}": int(n) for (s, p), n in by["text"].nunique().items()},
        "label_source": {
            f"{s}/{src}": int(n)
            for (s, src), n in final.groupby(["source", "label_source"]).size().items()
        },
        "review_outcomes": outcomes,
        "crops_corrected_or_dropped": corrected,
        "near_duplicate_texts_to_audit": {
            s: [f"{a}~{b}" for a, b in near_duplicate_texts(g["text"])]
            for s, g in final.groupby("source")
        },
        "np1_texts_moved_to_test": moved,
        "texts_in_test_and_train_or_val": sorted(leaks),
        "labels_not_matching_region_format": int(len(invalid)),
    }
    (args.data / "ocr_dataset_summary.json").write_text(json.dumps(summary, indent=2), "utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
