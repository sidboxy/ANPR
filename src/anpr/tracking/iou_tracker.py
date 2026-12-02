"""Lightweight multi-object tracker: IoU matching on constant-velocity predicted boxes.

Why this tracker and not SORT/ByteTrack: the detector runs on every frame at video rate, so
a car moves only a few percent of its width between frames and box overlap alone links
detections reliably. A per-track constant-velocity step (smoothed box displacement) keeps
fast or strided cars overlapping their prediction, and a few frames of grace bridge missed
detections. A Kalman filter or appearance embeddings would add cost and code for little gain
here; the tracker only has to group the plate readings of one car for voting.

Matching is greedy by descending IoU (equivalent to Hungarian assignment when overlaps are
unambiguous, which is the common case for cars in separate lanes).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

import numpy as np

from anpr.geometry import Box


@dataclass
class Track:
    """One tracked object.

    Attributes:
        track_id: Stable id, unique within a tracker (starting at 1).
        box: Last matched box ``(x1, y1, x2, y2)``.
        velocity: Smoothed per-frame box displacement.
        first_frame: Frame index of the first detection.
        last_frame: Frame index of the last matched detection.
        hits: Number of matched detections.
    """

    track_id: int
    box: Box
    first_frame: int
    last_frame: int
    velocity: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    hits: int = 1

    def predict(self, frame: int) -> Box:
        """Box extrapolated to ``frame`` with the smoothed velocity."""
        dt = frame - self.last_frame
        return tuple(b + v * dt for b, v in zip(self.box, self.velocity))


def iou_matrix(a: Sequence[Box], b: Sequence[Box]) -> np.ndarray:
    """Pairwise IoU of two box lists, shape ``(len(a), len(b))``."""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def greedy_match(scores: np.ndarray, threshold: float) -> List[Tuple[int, int]]:
    """Pairs ``(row, col)`` matched greedily by descending score, each used once."""
    pairs: List[Tuple[int, int]] = []
    if scores.size == 0:
        return pairs
    used_r, used_c = set(), set()
    for flat in np.argsort(-scores, axis=None, kind="stable"):
        r, c = np.unravel_index(flat, scores.shape)
        if scores[r, c] < threshold:
            break
        if r in used_r or c in used_c:
            continue
        pairs.append((int(r), int(c)))
        used_r.add(r)
        used_c.add(c)
    return pairs


@dataclass
class IouTracker:
    """Assign stable ids to per-frame boxes.

    Args:
        iou_threshold: Minimum IoU between a detection and a track's predicted box.
        max_missed: Frames a track survives without a match.
        momentum: Weight of the previous velocity in the smoothed velocity update.
    """

    iou_threshold: float = 0.3
    max_missed: int = 15
    momentum: float = 0.7
    tracks: List[Track] = field(default_factory=list)
    finished: List[Track] = field(default_factory=list)
    _next_id: int = 1

    def update(self, boxes: Sequence[Box], frame: int) -> List[int]:
        """Match ``boxes`` (detections of ``frame``) to tracks; return one track id per box.

        Frames must be given in increasing order (gaps are fine, e.g. a frame stride).
        """
        self._retire(frame)  # a track lost for too long must not be matched after a gap
        predicted = [t.predict(frame) for t in self.tracks]
        pairs = greedy_match(iou_matrix(predicted, boxes), self.iou_threshold)
        ids = [0] * len(boxes)
        for ti, di in pairs:
            track = self.tracks[ti]
            dt = max(frame - track.last_frame, 1)
            step = [(n - o) / dt for n, o in zip(boxes[di], track.box)]
            m = self.momentum if track.hits > 1 else 0.0
            track.velocity = tuple(m * v + (1 - m) * s for v, s in zip(track.velocity, step))
            track.box = tuple(float(v) for v in boxes[di])
            track.last_frame = frame
            track.hits += 1
            ids[di] = track.track_id
        for di, box in enumerate(boxes):
            if not ids[di]:
                track = Track(self._next_id, tuple(float(v) for v in box), frame, frame)
                self._next_id += 1
                self.tracks.append(track)
                ids[di] = track.track_id
        return ids

    def _retire(self, frame: int) -> None:
        alive = []
        for t in self.tracks:
            (alive if frame - t.last_frame <= self.max_missed else self.finished).append(t)
        self.tracks = alive

    def all_tracks(self) -> List[Track]:
        """Finished and active tracks, by id."""
        return sorted(self.finished + self.tracks, key=lambda t: t.track_id)
