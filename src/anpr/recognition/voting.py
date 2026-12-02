"""Multi-frame plate reading: combine every reading of one tracked car into a single plate.

A single frame is often a poor view (motion blur, the plate entering the frame, a partial
occlusion); across a track the plate is seen tens of times. Each reading is post-processed
with the region's format rules (:func:`anpr.data.plate_text.extract_plate`), then the strings
vote with weight ``confidence x format factor``: readings that fit the plate format count
fully, the rest count :attr:`PlateVoter.invalid_weight` (they still win when no valid reading
exists, e.g. a foreign plate). The best single reading (highest confidence) is kept too, so
"best crop" and "vote" can be compared.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

from anpr.data.plate_text import extract_plate, is_valid_plate_for, normalize_plate


@dataclass(frozen=True)
class PlateVote:
    """Outcome of a track's vote.

    Attributes:
        text: Winning plate string.
        score: Its summed vote weight.
        share: ``score`` / total weight of all readings (agreement, 0..1).
        support: Number of readings of the winning string.
        reads: Number of readings that voted.
        valid: Whether ``text`` fits the region's plate format.
        best_text: Post-processed text of the single most confident reading.
        best_conf: Confidence of that reading.
        best_frame: Frame of that reading.
    """

    text: str
    score: float
    share: float
    support: int
    reads: int
    valid: bool
    best_text: str
    best_conf: float
    best_frame: int


@dataclass
class PlateVoter:
    """Accumulate the readings of one track.

    Args:
        region: Plate format region (``"GB"``, ``"IN"``, ``"VN"``), or None for no format rules.
        min_length: Shorter readings (partial plates) are ignored.
        invalid_weight: Weight factor of readings that do not fit the format.
    """

    region: Optional[str] = None
    min_length: int = 4
    invalid_weight: float = 0.25
    scores: Dict[str, float] = field(default_factory=dict)
    counts: Dict[str, int] = field(default_factory=dict)
    _best: tuple = ("", 0.0, -1)

    def postprocess(self, text: str) -> str:
        """Normalise ``text`` and apply the region's format rules."""
        return extract_plate(text, self.region) if self.region else normalize_plate(text)

    def is_valid(self, text: str) -> bool:
        """Whether ``text`` fits the region's format (always True without a region)."""
        return is_valid_plate_for(text, self.region) if self.region else True

    def add(self, text: str, conf: float, frame: int = -1) -> Optional[str]:
        """Add one reading; returns its post-processed text, or None if it was ignored."""
        plate = self.postprocess(text)
        if len(plate) < self.min_length or conf <= 0:
            return None
        weight = conf * (1.0 if self.is_valid(plate) else self.invalid_weight)
        self.scores[plate] = self.scores.get(plate, 0.0) + weight
        self.counts[plate] = self.counts.get(plate, 0) + 1
        if conf > self._best[1]:
            self._best = (plate, float(conf), frame)
        return plate

    @property
    def reads(self) -> int:
        """Number of readings that voted."""
        return sum(self.counts.values())

    def result(self) -> Optional[PlateVote]:
        """The winning plate, or None before any usable reading."""
        if not self.scores:
            return None
        text = max(self.scores, key=lambda t: (self.scores[t], self.counts[t], t))
        total = sum(self.scores.values())
        best_text, best_conf, best_frame = self._best
        return PlateVote(
            text=text,
            score=round(self.scores[text], 4),
            share=round(self.scores[text] / total, 4) if total else 0.0,
            support=self.counts[text],
            reads=self.reads,
            valid=self.is_valid(text),
            best_text=best_text,
            best_conf=round(best_conf, 4),
            best_frame=best_frame,
        )
