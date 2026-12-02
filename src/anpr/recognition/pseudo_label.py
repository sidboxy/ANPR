"""Pseudo-labelling of plate text with a confident OCR reading confirmed by independent views.

The archive photographs the same cars many times (different days, crops and zoom levels). A
reading is accepted automatically only if:

* it matches the region's plate format (after a format-aware correction of systematic
  confusions such as ``G`` read as ``6``), and
* it is *confirmed*: either a second, independent engine reads the same string, or the same
  string is read confidently (and without correction) on at least ``min_support`` crops.
  A random recogniser error rarely produces the same wrong 8-9 character string on several
  different images.

Every other crop goes to human review with the reading pre-filled.

Why not EasyOCR as the second engine: on the Vietnamese plate font it reads the leading ``5``
as ``6`` on almost every crop, so the two engines practically never agree (0/40 in a trial).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

from anpr.data.plate_text import correct_plate_for, is_valid_plate_for, normalize_plate

#: Status of a crop that needs no review.
ACCEPTED = "accepted"
#: Status of a crop that a human must check.
REVIEW = "review"


def correct_plate(text: str, region: str) -> str:
    """Apply the region's format-aware character correction (identity for unknown regions)."""
    return correct_plate_for(text, region)


@dataclass(frozen=True)
class EngineReading:
    """One OCR engine's reading of a crop (raw text, confidence in ``[0, 1]``)."""

    text: str
    conf: float

    @property
    def plate(self) -> str:
        """The normalised plate string (upper case, separators removed)."""
        return normalize_plate(self.text)


@dataclass(frozen=True)
class LabelDecision:
    """Proposed label for a crop.

    Attributes:
        text: Proposed normalised plate text ("" if nothing usable was read).
        status: :data:`ACCEPTED` or :data:`REVIEW`.
        reason: Why the crop was sent to review ("" when accepted).
    """

    text: str
    status: str
    reason: str = ""


def decide_label(
    reading: EngineReading,
    region: str,
    confirmed: Mapping[str, int],
    second: Optional[EngineReading] = None,
    min_conf: float = 0.9,
    min_support: int = 2,
) -> LabelDecision:
    """Turn one crop's reading into an accepted label or a review item.

    The candidate text is the reading itself if it is a valid plate, else its format-corrected
    version. It is accepted when an independent engine reads the same string, or when enough
    *confident, valid, uncorrected* readings of other views (``confirmed``) agree with it: a
    confident reading needs one other view (it is counted itself), a low-confidence or
    corrected reading needs ``min_support`` other views.

    Args:
        reading: Reading of the primary engine.
        region: Plate format region passed to :func:`is_valid_plate_for`.
        confirmed: Counts of confident, valid readings per string (:func:`confirmed_counts`).
        second: Optional reading of an independent engine.
        min_conf: Confidence a reading needs to count as confident.
        min_support: Number of agreeing confident readings that confirms a string.
    """
    text = reading.plate
    if not text:
        return LabelDecision("", REVIEW, "no_reading")
    corrected = False
    if not is_valid_plate_for(text, region):
        fixed = correct_plate(text, region)
        if not is_valid_plate_for(fixed, region):
            return LabelDecision(text, REVIEW, "invalid_format")
        text, corrected = fixed, True
    if second is not None and second.plate == text:
        return LabelDecision(text, ACCEPTED)
    if confirmed.get(text, 0) >= min_support:
        return LabelDecision(text, ACCEPTED)
    if corrected:
        return LabelDecision(text, REVIEW, "format_corrected")
    if reading.conf < min_conf:
        return LabelDecision(text, REVIEW, "low_conf")
    return LabelDecision(text, REVIEW, "single_view")


def confirmed_counts(
    readings: Sequence[EngineReading], regions: Sequence[str], min_conf: float = 0.9
) -> Counter:
    """Count the confident readings that are valid plates as read (no correction applied)."""
    return Counter(
        r.plate
        for r, region in zip(readings, regions)
        if r.conf >= min_conf and is_valid_plate_for(r.plate, region)
    )
