"""Per-vehicle human review of auto-labels.

Auto-labelling flags frames, but many flagged frames show the *same* vehicle (video frames,
repeat listings). Reviewing per vehicle instead of per frame cuts the work roughly in half and
keeps labels consistent: one decision is propagated to every frame of that vehicle.

Decisions:

* ``accept`` (with a class) - labels are fine; the plate owner's class is set to the chosen
  class on *every* frame of the vehicle.
* ``drop`` - exclude the vehicle's flagged frames from the dataset.
* ``fix`` - boxes are wrong; exclude for now and list the frames for manual editing (CVAT).

Applying decisions is idempotent: labels are always rebuilt from a pristine backup of the
auto-labels (``labels_auto/``), so decisions can be revised and re-applied safely.
"""

from __future__ import annotations

import json
import shutil
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from anpr.classes import CLASS_TO_ID, VEHICLE_CLASSES
from anpr.data.split import vehicle_group_key
from anpr.data.yolo_io import YoloRow, format_yolo_rows, yolo_to_xyxy
from anpr.geometry import box_area, containment

ACTIONS: Tuple[str, ...] = ("accept", "drop", "fix")

#: Review order: test labels must be trustworthy first, then val, then train.
SPLIT_PRIORITY: Dict[str, int] = {"test": 0, "val": 1, "train": 2}


@dataclass(frozen=True)
class ReviewDecision:
    """A reviewer's decision for one vehicle.

    Raises:
        ValueError: On an unknown action, or ``accept`` with an unknown vehicle class.
    """

    action: str
    owner_class: str = ""

    def __post_init__(self) -> None:
        if self.action not in ACTIONS:
            raise ValueError(f"Unknown action {self.action!r}; expected one of {ACTIONS}")
        if self.action == "accept" and self.owner_class not in VEHICLE_CLASSES:
            raise ValueError(f"accept needs a vehicle class, got {self.owner_class!r}")


@dataclass
class ReviewGroup:
    """All frames of one vehicle that contain at least one flagged frame.

    Attributes:
        key: Vehicle group key (see :func:`anpr.data.split.vehicle_group_key`).
        flagged_ids: Frames in ``review``/``reject`` tier (shown to the reviewer).
        all_ids: Every frame of the vehicle (the decision's class is applied to all of them).
        split: Split of the vehicle (all frames share it thanks to grouped splitting).
        suggested_class: Score-weighted majority plate-owner class over all frames, or "".
        reasons: Count of auto-label reasons across flagged frames.
        flagged_with_owner: Number of flagged frames that have a plate-owner box.
    """

    key: str
    flagged_ids: List[str]
    all_ids: List[str]
    split: str
    suggested_class: str
    reasons: Dict[str, int] = field(default_factory=dict)
    flagged_with_owner: int = 0


def _add_group_column(manifest: pd.DataFrame) -> pd.DataFrame:
    valid = manifest["plate_valid"].astype(str).str.lower() == "true"
    keys = [
        vehicle_group_key(t, v, i)
        for t, v, i in zip(manifest["plate_text"], valid, manifest["image_id"])
    ]
    return manifest.assign(group=keys)


def suggest_class(owner_classes: List[str], owner_scores: List[float]) -> str:
    """Return the score-weighted majority class, ignoring frames without an owner."""
    votes: Dict[str, float] = defaultdict(float)
    for cls, score in zip(owner_classes, owner_scores):
        if cls:
            votes[cls] += float(score)
    return max(votes.items(), key=lambda kv: kv[1])[0] if votes else ""


def _group_split(group: pd.DataFrame) -> str:
    """Return the vehicle's split, ignoring frames excluded from splitting (e.g. rejects)."""
    if "split" not in group:
        return ""
    splits = [s for s in group["split"] if s in SPLIT_PRIORITY]
    return splits[0] if splits else "excluded"


def build_review_groups(manifest: pd.DataFrame) -> List[ReviewGroup]:
    """Group flagged frames by vehicle, ordered test -> val -> train, largest groups first.

    Args:
        manifest: Auto-label manifest with a ``split`` column (``manifest_splits.csv``).
    """
    df = _add_group_column(manifest)
    groups: List[ReviewGroup] = []
    for key, g in df.groupby("group", sort=False):
        flagged = g[g["tier"].isin(["review", "reject"])]
        if flagged.empty:
            continue
        reasons: Counter = Counter()
        for r in flagged["reasons"]:
            reasons.update(x for x in str(r).split(";") if x)
        groups.append(
            ReviewGroup(
                key=str(key),
                flagged_ids=flagged["image_id"].tolist(),
                all_ids=g["image_id"].tolist(),
                split=_group_split(g),
                suggested_class=suggest_class(
                    g["owner_class"].tolist(), g["owner_score"].astype(float).tolist()
                ),
                reasons=dict(reasons.most_common()),
                flagged_with_owner=int((flagged["owner_class"] != "").sum()),
            )
        )
    groups.sort(key=lambda gr: (SPLIT_PRIORITY.get(gr.split, 9), -len(gr.flagged_ids), gr.key))
    return groups


def load_decisions(path: Path) -> Dict[str, ReviewDecision]:
    """Load saved decisions (group key -> decision); empty if the file does not exist."""
    path = Path(path)
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {k: ReviewDecision(**v) for k, v in raw.items()}


def save_decisions(path: Path, decisions: Mapping[str, ReviewDecision]) -> None:
    """Atomically save decisions as JSON."""
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps({k: asdict(v) for k, v in decisions.items()}, indent=2), encoding="utf-8"
    )
    tmp.replace(path)


def relabel_plate_owner(
    label_text: str, new_class_id: int, min_containment: float = 0.8
) -> Tuple[str, bool]:
    """Set the class of the vehicle box that contains the plate in a YOLO label file's text.

    The owner is chosen exactly as during auto-labelling: highest plate containment, ties
    broken by the smallest box.

    Returns:
        ``(new_label_text, changed)`` where ``changed`` is False if no owner box was found.
    """
    rows = [
        (int(p[0]), *map(float, p[1:]))
        for p in (line.split() for line in label_text.splitlines())
        if len(p) == 5
    ]
    best = find_plate_owner_index(rows, min_containment)  # type: ignore[arg-type]
    if best is None:
        return label_text, False
    rows[best] = (new_class_id, *rows[best][1:])
    return format_yolo_rows(rows), True  # type: ignore[arg-type]


def find_plate_owner_index(
    rows: Sequence[YoloRow], min_containment: float = 0.8, plate_id: Optional[int] = None
) -> Optional[int]:
    """Return the index of the vehicle row that owns the first plate row, or None.

    Same rule as auto-labelling: highest plate containment, ties broken by the smallest box.
    ``plate_id`` defaults to the unified taxonomy's plate id (pass it for re-indexed subsets).
    """
    if plate_id is None:
        plate_id = CLASS_TO_ID["plate"]
    plates = [yolo_to_xyxy(r) for r in rows if r[0] == plate_id]
    if not plates:
        return None
    best: Optional[int] = None
    best_key = (-1.0, 0.0)
    for idx, row in enumerate(rows):
        if row[0] == plate_id:
            continue
        box = yolo_to_xyxy(row)
        cont = containment(plates[0], box)
        key = (round(cont, 2), -box_area(box))
        if cont >= min_containment and key > best_key:
            best, best_key = idx, key
    return best


def apply_decisions(
    data_dir: Path,
    manifest: pd.DataFrame,
    decisions: Mapping[str, ReviewDecision],
) -> pd.DataFrame:
    """Apply review decisions to labels and return the updated manifest.

    ``labels/`` is rebuilt from ``labels_auto/`` (created from the current labels on first
    use), so repeated application with edited decisions is safe.

    Manifest changes per decided vehicle:

    * accept: ``owner_class`` set on every frame with an owner box; flagged frames become
      tier ``accept``; ``reviewed`` = True.
    * drop / fix: flagged frames become tier ``dropped`` / ``fix``; accepted frames of the same
      vehicle are kept unchanged.

    Returns:
        The updated manifest (also written to ``manifest_reviewed.csv`` by the caller).
    """
    data_dir = Path(data_dir)
    labels, backup = data_dir / "labels", data_dir / "labels_auto"
    if not backup.exists():
        shutil.copytree(labels, backup)
    for f in backup.glob("*.txt"):
        shutil.copyfile(f, labels / f.name)

    df = _add_group_column(manifest.copy())
    df["reviewed"] = False
    df["review_action"] = ""
    for key, decision in decisions.items():
        in_group = df["group"] == key
        flagged = in_group & df["tier"].isin(["review", "reject"])
        df.loc[in_group, "reviewed"] = True
        df.loc[in_group, "review_action"] = decision.action
        if decision.action == "accept":
            new_id = CLASS_TO_ID[decision.owner_class]
            for idx in df.index[in_group]:
                label_path = labels / f"{df.at[idx, 'image_id']}.txt"
                text, changed = relabel_plate_owner(label_path.read_text(encoding="utf-8"), new_id)
                if changed:
                    label_path.write_text(text, encoding="utf-8")
                    df.at[idx, "owner_class"] = decision.owner_class
            df.loc[flagged, "tier"] = "accept"
        else:
            df.loc[flagged, "tier"] = "dropped" if decision.action == "drop" else "fix"
    return df.drop(columns="group")
