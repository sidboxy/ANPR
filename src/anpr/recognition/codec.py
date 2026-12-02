"""Character set and CTC label coding shared by the trained recognisers."""

from __future__ import annotations

import string
from typing import List, Sequence, Tuple

import numpy as np

#: Plate alphabet: digits then upper-case letters. Index 0 is reserved for the CTC blank.
CHARSET: str = string.digits + string.ascii_uppercase
BLANK: int = 0


def encode(text: str, charset: str = CHARSET) -> List[int]:
    """Map a normalised plate string to class indices (1-based; 0 is the blank).

    Raises:
        ValueError: If ``text`` contains a character outside ``charset``.
    """
    try:
        return [charset.index(c) + 1 for c in text]
    except ValueError as exc:
        raise ValueError(f"{text!r} has characters outside the charset") from exc


def ctc_greedy_decode(log_probs: np.ndarray, charset: str = CHARSET) -> List[Tuple[str, float]]:
    """Greedy CTC decoding: best class per step, merge repeats, drop blanks.

    Args:
        log_probs: ``(batch, steps, classes)`` log-probabilities (or logits).
        charset: Alphabet without the blank.

    Returns:
        One ``(text, confidence)`` per sample; the confidence is the product of the per-step
        maxima over the emitted (non-blank, non-repeat) steps, a common CTC sequence score.
    """
    probs = np.exp(log_probs - log_probs.max(-1, keepdims=True))
    probs /= probs.sum(-1, keepdims=True)
    best = probs.argmax(-1)
    peak = probs.max(-1)
    out = []
    for seq, conf in zip(best, peak):
        chars, scores, prev = [], [], BLANK
        for k, p in zip(seq, conf):
            if k != BLANK and k != prev:
                chars.append(charset[k - 1])
                scores.append(p)
            prev = k
        out.append(("".join(chars), float(np.prod(scores)) if scores else 0.0))
    return out


def pad_targets(texts: Sequence[str], charset: str = CHARSET) -> Tuple[np.ndarray, np.ndarray]:
    """Encode a batch for ``torch.nn.CTCLoss``: concatenated targets and their lengths."""
    coded = [encode(t, charset) for t in texts]
    lengths = np.array([len(c) for c in coded], dtype=np.int64)
    flat = np.array([i for c in coded for i in c], dtype=np.int64)
    return flat, lengths
