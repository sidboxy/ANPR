"""Text-recognition metrics: edit distance, character error rate and plate accuracy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Tuple


def edit_distance(a: str, b: str) -> int:
    """Return the Levenshtein distance (insertions, deletions, substitutions) between strings.

    Example:
        >>> edit_distance("51G37307", "516373707")
        2
    """
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def closest(text: str, candidates: Iterable[str], max_distance: int) -> Optional[str]:
    """Return the candidate nearest to ``text`` if it is within ``max_distance`` (ties: first).

    Example:
        >>> closest("1F04275", ["51F04275", "51A01204"], 2)
        '51F04275'
    """
    best: Optional[Tuple[int, str]] = None
    for cand in candidates:
        d = edit_distance(text, cand)
        if d <= max_distance and (best is None or d < best[0]):
            best = (d, cand)
    return best[1] if best else None


@dataclass(frozen=True)
class RecognitionScores:
    """Aggregate recognition quality over a set of plates.

    Attributes:
        n: Number of plates.
        exact: Fraction of plates read exactly right.
        cer: Character error rate: total edit distance / total ground-truth characters.
        mean_ned: Mean normalised edit distance per plate (distance / max length).
    """

    n: int
    exact: float
    cer: float
    mean_ned: float


def score(predictions: Sequence[str], targets: Sequence[str]) -> RecognitionScores:
    """Score predicted plate strings against ground truth (both already normalised).

    Raises:
        ValueError: If the sequences differ in length.
    """
    if len(predictions) != len(targets):
        raise ValueError(f"{len(predictions)} predictions for {len(targets)} targets")
    if not targets:
        return RecognitionScores(0, 0.0, 0.0, 0.0)
    dists = [edit_distance(p, t) for p, t in zip(predictions, targets)]
    chars = sum(len(t) for t in targets)
    neds = [d / max(len(p), len(t), 1) for d, p, t in zip(dists, predictions, targets)]
    return RecognitionScores(
        n=len(targets),
        exact=sum(d == 0 for d in dists) / len(targets),
        cer=sum(dists) / max(chars, 1),
        mean_ned=sum(neds) / len(neds),
    )
