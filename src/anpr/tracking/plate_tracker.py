"""Per-car plate reading over a video: track cars, credit each plate reading, vote per car.

Used by the encoder process of the GPU pipeline (the one place that sees frames in order):

1. :class:`~anpr.tracking.iou_tracker.IouTracker` gives every car a stable id.
2. Each plate reading is credited to the car that contains the plate
   (:func:`plate_owners`).
3. Each car track votes over its readings (:class:`~anpr.recognition.voting.PlateVoter`).
4. At the end, :meth:`PlateTracker.rows` gives one row per car track and :func:`merge_by_plate`
   one row per distinct plate (a car whose track broke while it was hidden reappears as a new
   track with the same plate; two cars with one plate would be a cloned plate).
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from anpr.geometry import box_area, containment
from anpr.recognition.voting import PlateVoter
from anpr.tracking.iou_tracker import IouTracker

#: Columns of the per-track table.
TRACK_COLUMNS = [
    "track_id", "plate", "valid_format", "support", "reads", "share", "best_read", "best_conf",
    "best_frame", "first_frame", "last_frame", "car_frames",
]  # fmt: skip
#: Columns of the per-plate table.
PLATE_COLUMNS = [
    "plate", "valid_format", "support", "reads", "best_conf", "best_frame", "first_frame",
    "last_frame", "track_ids",
]  # fmt: skip


def plate_owners(
    plates: Sequence[tuple], cars: Sequence[tuple], car_ids: Sequence[int], min_cover: float = 0.5
) -> List[int]:
    """Track id of the car each plate belongs to (0 if no car contains it).

    Among the cars containing at least ``min_cover`` of the plate, the *smallest* wins: in
    queueing traffic the closer (bigger) car's box also covers the plate of the car behind
    it, whereas the farther car's box never reaches down to the closer car's plate.
    """
    owners = []
    for p in plates:
        candidates = [
            (box_area(c[:4]), tid)
            for c, tid in zip(cars, car_ids)
            if containment(p[:4], c[:4]) >= min_cover
        ]
        owners.append(min(candidates)[1] if candidates else 0)
    return owners


class PlateTracker:
    """Cars tracked across frames + one plate vote per track (feed frames in order).

    Args:
        region: Plate format region for post-processing and voting (None = no format rules).
        iou: Minimum IoU to continue a track.
        max_missed: Frames a track survives without a detection.
        min_support: Readings of the voted text before it counts as final.
    """

    def __init__(
        self,
        region: Optional[str] = None,
        iou: float = 0.3,
        max_missed: int = 30,
        min_support: int = 2,
    ) -> None:
        self.region = region
        self.min_support = min_support
        self.tracker = IouTracker(iou_threshold=iou, max_missed=max_missed)
        self.voters: Dict[int, PlateVoter] = {}
        self._format = PlateVoter(region)

    def update(self, frame: int, cars: Sequence[tuple], plates: Sequence[tuple]):
        """Track ``cars`` and credit plate readings to them.

        Args:
            frame: Frame index (increasing).
            cars: ``(x1, y1, x2, y2, score)`` per car.
            plates: ``(x1, y1, x2, y2, score[, text, conf])`` per plate.

        Returns:
            ``(car track ids, plate owner ids, plate texts)``; a text is the post-processed
            reading (None without OCR or if the reading was too short).
        """
        ids = self.tracker.update([c[:4] for c in cars], frame)
        owners = plate_owners(plates, cars, ids)
        texts: List[Optional[str]] = []
        for p, tid in zip(plates, owners):
            text = None
            if len(p) >= 7:
                if tid:
                    voter = self.voters.setdefault(tid, PlateVoter(self.region))
                    text = voter.add(p[5], p[6], frame)
                else:
                    text = self._format.postprocess(p[5])
            texts.append(text)
        return ids, owners, texts

    def label(self, track_id: int) -> str:
        """Car label: ``#id PLATE`` once final, ``#id PLATE?`` while support is low."""
        voter = self.voters.get(track_id)
        vote = voter.result() if voter is not None else None
        if vote is None:
            return f"#{track_id}"
        return f"#{track_id} {vote.text}" + ("" if vote.support >= self.min_support else "?")

    def rows(self) -> List[dict]:
        """One row per car track with plate readings (vote outcome + track span)."""
        rows = []
        for t in self.tracker.all_tracks():
            voter = self.voters.get(t.track_id)
            vote = voter.result() if voter is not None else None
            if vote is None:
                continue
            rows.append(
                {
                    "track_id": t.track_id,
                    "plate": vote.text,
                    "valid_format": vote.valid,
                    "support": vote.support,
                    "reads": vote.reads,
                    "share": vote.share,
                    "best_read": vote.best_text,
                    "best_conf": vote.best_conf,
                    "best_frame": vote.best_frame,
                    "first_frame": t.first_frame,
                    "last_frame": t.last_frame,
                    "car_frames": t.hits,
                }
            )
        return rows

    def summary(self, rows: List[dict], plates: List[dict]) -> Dict[str, object]:
        """Counts for the run statistics."""
        return {
            "car_tracks": len(self.tracker.all_tracks()),
            "tracks_with_reads": len(rows),
            "plate_reads": sum(r["reads"] for r in rows),
            "plates": len(plates),
            "plates_valid_format": sum(p["valid_format"] for p in plates),
            "region": self.region,
            "min_support": self.min_support,
        }


def merge_by_plate(rows: List[dict], min_support: int = 2) -> List[dict]:
    """One row per distinct plate of the tracks with ``support >= min_support``, by first seen."""
    merged: Dict[str, dict] = {}
    for r in rows:
        if r["support"] < min_support:
            continue
        m = merged.get(r["plate"])
        if m is None:
            merged[r["plate"]] = {
                "plate": r["plate"],
                "valid_format": r["valid_format"],
                "support": r["support"],
                "reads": r["reads"],
                "best_conf": r["best_conf"],
                "best_frame": r["best_frame"],
                "first_frame": r["first_frame"],
                "last_frame": r["last_frame"],
                "track_ids": str(r["track_id"]),
            }
            continue
        m["support"] += r["support"]
        m["reads"] += r["reads"]
        if r["best_conf"] > m["best_conf"]:
            m["best_conf"], m["best_frame"] = r["best_conf"], r["best_frame"]
        m["first_frame"] = min(m["first_frame"], r["first_frame"])
        m["last_frame"] = max(m["last_frame"], r["last_frame"])
        m["track_ids"] += f" {r['track_id']}"
    return sorted(merged.values(), key=lambda m: m["first_frame"])


def write_csv(path: Path, rows: List[dict], columns: List[str]) -> None:
    """Write ``rows`` with a fixed header (header only when empty)."""
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
