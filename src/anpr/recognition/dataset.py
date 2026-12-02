"""Final OCR dataset: merge the review into the crop manifest and split by plate text.

Label provenance (``label_source``):

* ``human``: NP_1 transcriptions (VOC object names).
* ``reviewed``: CarLongPlate text confirmed or typed in the review page.
* ``pseudo_confirmed``: CarLongPlate text accepted automatically (same valid string read
  confidently on several views) and not opened in the review. Allowed in train/val only.

Crops marked unreadable, skipped or never decided are dropped.
"""

from __future__ import annotations

from typing import Dict, Tuple

import pandas as pd

from anpr.data.split import SplitItem, grouped_split

#: Review decisions that keep a crop, and the provenance they give it.
KEEP_DECISIONS: Dict[str, str] = {"confirmed": "reviewed", "auto": "pseudo_confirmed"}


def merge_review(
    manifest: pd.DataFrame, pseudo: pd.DataFrame, review: pd.DataFrame
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Apply review decisions to the pending crops of ``manifest``.

    Args:
        manifest: ``manifest_crops.csv`` (all sources).
        pseudo: ``pseudo_labels.csv`` (one row per pending crop).
        review: ``ocr_review_labels.csv`` with ``crop_id, text, decision``.

    Returns:
        The labelled manifest (dropped crops removed) and the count of each review outcome.
    """
    decisions = review.set_index("crop_id")
    accepted = set(pseudo.loc[pseudo["status"] == "accepted", "crop_id"])
    proposed = pseudo.set_index("crop_id")["proposed"]
    out = manifest.copy()
    keep = []
    outcomes: Dict[str, int] = {}
    for i, row in out.iterrows():
        if row["label_source"] != "pending":
            keep.append(True)
            continue
        cid = row["crop_id"]
        if cid in decisions.index:
            decision, text = decisions.at[cid, "decision"], decisions.at[cid, "text"]
        elif cid in accepted:  # never shown as changed in the review export
            decision, text = "auto", proposed[cid]
        else:
            decision, text = "pending", ""
        outcomes[decision] = outcomes.get(decision, 0) + 1
        source = KEEP_DECISIONS.get(decision)
        if source is None or not str(text):
            keep.append(False)
            continue
        out.at[i, "text"] = str(text)
        out.at[i, "label_source"] = source
        keep.append(True)
    return out[keep].reset_index(drop=True), outcomes


def near_duplicate_texts(texts, max_distance: int = 1) -> list:
    """Pairs of distinct plate strings within ``max_distance`` edits (label-audit candidates).

    Two strings one character apart are usually the *same* car with one mislabelled crop
    group (an OCR misread accepted in review, or a transcription typo); they are also a
    train/test leak when the two groups land in different splits. Each pair needs a human
    decision: some are genuinely different plates (e.g. ``51G25181`` vs ``51G25481``).
    """
    from itertools import combinations

    from anpr.recognition.metrics import edit_distance

    unique = sorted(set(texts))
    return [(a, b) for a, b in combinations(unique, 2) if edit_distance(a, b) <= max_distance]


def apply_corrections(df: pd.DataFrame, corrections: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Apply audited label corrections (``source, old_text, new_text``; empty = drop crops).

    Returns:
        The corrected manifest and the number of crops changed or dropped.
    """
    out = df.copy()
    changed = 0
    drop = pd.Series(False, index=out.index)
    for row in corrections.itertuples(index=False):
        mask = (out["source"] == row.source) & (out["text"] == row.old_text)
        changed += int(mask.sum())
        if str(row.new_text):
            out.loc[mask, "text"] = row.new_text
        else:
            drop |= mask
    return out[~drop].reset_index(drop=True), changed


def move_text_leaks_to_test(df: pd.DataFrame, source: str) -> Tuple[pd.DataFrame, list]:
    """Move every crop of a plate text found in test *and* train/val of ``source`` to test.

    NP_1's detector split groups only *valid* plate strings, so a few oddly formatted ones
    span splits. For OCR that is leakage; moving them to test keeps the OCR training set free
    of test strings (OCR never trains on them, so the detector split is unaffected).
    """
    out = df.copy()
    rows = out[out["source"] == source]
    test = set(rows.loc[rows["split"] == "test", "text"])
    leaks = sorted(test & set(rows.loc[rows["split"] != "test", "text"]))
    out.loc[rows.index[rows["text"].isin(leaks)], "split"] = "test"
    return out, leaks


def assign_text_splits(
    df: pd.DataFrame,
    source: str,
    ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 42,
    balance: str = "plates",
) -> pd.DataFrame:
    """Give the crops of ``source`` a train/val/test split grouped by plate text.

    A plate never spans splits. ``balance="plates"`` makes the *unique plates* follow
    ``ratios`` (each plate counts once, however many crops it has); ``"crops"`` balances crop
    counts instead, which with a few heavily photographed cars leaves train with few distinct
    plates. Unverified (``pseudo_confirmed``) plates are kept out of test, so every test label
    is human-verified.
    """
    if balance not in ("plates", "crops"):
        raise ValueError(f"balance must be 'plates' or 'crops', got {balance!r}")
    out = df.copy()
    rows = out[out["source"] == source]
    verified = rows.groupby("text")["label_source"].agg(lambda s: (s != "pseudo_confirmed").all())
    units = (
        [(t, t) for t in sorted(set(rows["text"]))]
        if balance == "plates"
        else list(zip(rows["crop_id"], rows["text"]))
    )
    items = [
        SplitItem(uid, f"plate:{t}", "verified" if verified[t] else "unverified")
        for uid, t in units
    ]
    split = grouped_split([it for it in items if it.stratum == "verified"], ratios, seed)
    tv = ratios[0] + ratios[1]
    split.update(
        grouped_split(
            [it for it in items if it.stratum == "unverified"],
            (ratios[0] / tv, ratios[1] / tv, 0.0),
            seed,
        )
    )
    keys = rows["text"] if balance == "plates" else rows["crop_id"]
    out.loc[rows.index, "split"] = keys.map(split)
    return out
