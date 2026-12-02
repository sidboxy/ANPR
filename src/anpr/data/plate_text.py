"""Normalisation, validation and format-aware correction of licence-plate strings.

Regions covered (see :data:`REGIONS`):

* **IN** (India, the training data): standard ``SS DD L{0-3} NNNN`` e.g. ``MH01DE2780``,
  ``KL54H369`` (older plates may have fewer than four trailing digits), and the Bharat (BH)
  series ``YY BH NNNN L{1-2}`` e.g. ``22BH1234AA``. Validation only.
* **VN** (Vietnam, CarLongPlate OCR data): ``NN L[L] [N]NNNN[N]``, with position-wise
  letter/digit correction (used for pseudo-labelling).
* **GB** (United Kingdom, the test video): current ``LL NN LLL`` plus the older prefix and
  suffix formats, with position-wise correction of the current format (``O``/``0`` share a
  glyph on UK plates).

:func:`extract_plate` is the post-processing step applied to every OCR reading.
"""

from __future__ import annotations

import re

_STANDARD = re.compile(r"^[A-Z]{2}\d{1,2}[A-Z]{0,3}\d{1,4}$")
_BH_SERIES = re.compile(r"^\d{2}BH\d{4}[A-Z]{1,2}$")

#: Two-letter state / union-territory codes currently or historically in use.
STATE_CODES: frozenset[str] = frozenset(
    "AN AP AR AS BR CG CH DD DL DN GA GJ HP HR JH JK KA KL LA LD MH ML MN MP MZ NL OD OR "
    "PB PY RJ SK TN TR TS UK UA UP WB".split()
)

#: Annotation values that mark a plate as present but unreadable.
UNREADABLE_TOKENS: frozenset[str] = frozenset({"BLUR", "BLURRED", "UNREADABLE", "DEVANAGRI"})


def normalize_plate(text: str) -> str:
    """Upper-case a plate string and strip whitespace and separators.

    Example:
        >>> normalize_plate(" mh-01 de 2780 ")
        'MH01DE2780'
    """
    return re.sub(r"[^A-Za-z0-9]", "", text).upper()


def is_unreadable(text: str) -> bool:
    """Return True if the annotation marks the plate as unreadable (e.g. ``blur``)."""
    return normalize_plate(text) in UNREADABLE_TOKENS


def is_valid_plate(text: str) -> bool:
    """Return True if ``text`` matches a known Indian plate format with a known state code."""
    plate = normalize_plate(text)
    if _BH_SERIES.match(plate):
        return True
    return bool(_STANDARD.match(plate)) and plate[:2] in STATE_CODES


#: Vietnamese plates: 2-digit province, series of 1-2 letters (motorbikes add a digit), then a
#: 4-5 digit number, e.g. ``51A-691.72`` -> ``51A69172``, ``50LD-044.11``, ``59-B1 378.58``.
_VN_PLATE = re.compile(r"^\d{2}[A-Z]{1,2}\d?\d{4,5}$")


def is_valid_vn_plate(text: str) -> bool:
    """Return True if ``text`` matches the Vietnamese plate format (separators ignored).

    Example:
        >>> is_valid_vn_plate("51A-691.72")
        True
    """
    return bool(_VN_PLATE.match(normalize_plate(text)))


#: Systematic OCR confusions on the Vietnamese plate font, by the character class required.
_VN_TO_LETTER = {"0": "D", "2": "Z", "4": "A", "5": "S", "6": "G", "8": "B"}
_VN_TO_DIGIT = {
    "O": "0",
    "D": "0",
    "Q": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "S": "5",
    "G": "6",
    "B": "8",
    "A": "4",
    "T": "7",
}


def correct_vn_plate(text: str) -> str:
    """Fix character confusions that the Vietnamese plate format makes unambiguous.

    The first two characters (province code) must be digits and the third (series) a letter,
    so e.g. a recogniser reading ``516-495.39`` (``G`` read as ``6``) becomes ``51G49539``.
    Other positions are ambiguous (the series may have a second letter) and are left alone.

    Example:
        >>> correct_vn_plate("514-012.04")
        '51A01204'
    """
    plate = normalize_plate(text)
    if len(plate) < 3:
        return plate
    head = "".join(_VN_TO_DIGIT.get(c, c) for c in plate[:2])
    series = _VN_TO_LETTER.get(plate[2], plate[2])
    return head + series + plate[3:]


#: Great Britain: current format (since 2001) ``LL NN LLL`` (area code, age identifier, random
#: letters), plus the older prefix ``L NNN LLL`` and suffix ``LLL NNN L`` formats.
_GB_CURRENT = re.compile(r"^[A-Z]{2}\d{2}[A-Z]{3}$")
_GB_OLDER = re.compile(r"^([A-Z]\d{1,3}[A-Z]{3}|[A-Z]{3}\d{1,3}[A-Z])$")
_GB_TO_LETTER = {"0": "O", "2": "Z", "4": "A", "5": "S", "6": "G", "7": "T", "8": "B"}


def is_valid_gb_plate(text: str) -> bool:
    """Return True if ``text`` matches a GB plate format (current, prefix or suffix).

    Example:
        >>> is_valid_gb_plate("GX15 OGJ")
        True
    """
    plate = normalize_plate(text)
    return bool(_GB_CURRENT.match(plate) or _GB_OLDER.match(plate))


def correct_gb_plate(text: str) -> str:
    """Fix letter/digit confusions in a 7-character reading of a current-format GB plate.

    The GB plate font draws ``O`` and ``0`` with the same glyph, and a recogniser trained on
    digit-heavy plates reads ``Z`` as ``2`` or ``D`` as ``0``. The current format fixes the class
    of every position (``LL NN LLL``), so each confusion is unambiguous. Readings that are
    already valid in any GB format (including the older ones) or not 7 long are left alone.

    Example:
        >>> correct_gb_plate("KH0522K")
        'KH05ZZK'
    """
    plate = normalize_plate(text)
    if len(plate) != 7 or is_valid_gb_plate(plate):
        return plate
    digits = "".join(_VN_TO_DIGIT.get(c, c) for c in plate[2:4])
    return _to_letters(plate[:2]) + digits + _to_letters(plate[4:])


def _to_letters(part: str) -> str:
    return "".join(_GB_TO_LETTER.get(c, c) for c in part)


_VALIDATORS = {"IN": is_valid_plate, "VN": is_valid_vn_plate, "GB": is_valid_gb_plate}
#: Format-driven corrections per region (regions without one keep the reading).
_CORRECTORS = {"VN": correct_vn_plate, "GB": correct_gb_plate}
#: Plate regions with a format validator.
REGIONS = tuple(_VALIDATORS)


def is_valid_plate_for(text: str, region: str) -> bool:
    """Validate ``text`` against the plate format of ``region`` (``"IN"``, ``"VN"``, ``"GB"``).

    Raises:
        ValueError: For an unknown region.
    """
    if region not in _VALIDATORS:
        raise ValueError(f"unknown plate region {region!r}")
    return _VALIDATORS[region](text)


def correct_plate_for(text: str, region: str) -> str:
    """Apply the format-driven character correction of ``region`` (identity if it has none)."""
    corrector = _CORRECTORS.get(region)
    return corrector(text) if corrector else normalize_plate(text)


#: Longest legal plate per region (IN ``SS DD LLL NNNN``; VN ``DD LL D NNNNN``; GB ``LLNNLLL``).
MAX_PLATE_LENGTH = {"IN": 11, "VN": 10, "GB": 7}
#: Shortest plate accepted when extracting a plate from a longer reading.
MIN_EXTRACTED_LENGTH = 7
#: Words printed on or around plates that engines read as part of the plate.
OVERLAY_TOKENS = ("TEMP", "IND")


def extract_plate(text: str, region: str) -> str:
    """Post-process an OCR reading into the most plausible plate string of ``region``.

    1. The normalised reading if it is a valid plate.
    2. Else its format-corrected version (VN, GB: see :func:`correct_plate_for`) if valid.
    3. Else the reading without overlay words (``TEMP``, the ``IND`` hologram) if valid.
    4. Else, if the reading is longer than any legal plate, the longest valid plate (at least
       :data:`MIN_EXTRACTED_LENGTH` characters) *inside* it: engines also read dealer names or
       validity dates around the plate, e.g. ``MH01AL9693AUTOHANGAR``. Shorter readings are
       kept: real plates that break the format (fancy or old registrations) must not be cut.
    5. Else the (corrected) reading unchanged.

    Example:
        >>> extract_plate("MH01AL9693AUTOHANGAR", "IN")
        'MH01AL9693'
    """
    plate = normalize_plate(text)
    corrects = region in _CORRECTORS
    candidates = [plate]
    if corrects:
        candidates.append(correct_plate_for(plate, region))
    stripped = plate
    for token in OVERLAY_TOKENS:
        stripped = stripped.replace(token, "")
    candidates.append(stripped)
    for cand in candidates:
        if is_valid_plate_for(cand, region):
            return cand
    fallback = candidates[1] if corrects else plate
    if len(plate) <= MAX_PLATE_LENGTH[region]:
        return fallback
    for cand in candidates:
        for length in range(len(cand) - 1, MIN_EXTRACTED_LENGTH - 1, -1):
            for start in range(len(cand) - length + 1):
                piece = cand[start : start + length]
                if corrects and not is_valid_plate_for(piece, region):
                    piece = correct_plate_for(piece, region)
                if is_valid_plate_for(piece, region):
                    return piece
    return fallback


def plate_state(text: str) -> str | None:
    """Return the two-letter state code of a standard plate, ``"BH"`` for BH series, else None."""
    plate = normalize_plate(text)
    if _BH_SERIES.match(plate):
        return "BH"
    if _STANDARD.match(plate) and plate[:2] in STATE_CODES:
        return plate[:2]
    return None
