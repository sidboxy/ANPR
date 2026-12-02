"""Interactive per-vehicle review of auto-labels, then apply decisions and rebuild splits.

One screen per vehicle shows up to ``--max-frames`` of its flagged frames. A single key press
decides the whole vehicle; decisions are saved after every key, so you can quit and resume.

Keys:
    ENTER / SPACE   accept with the suggested class
    c w a b t       accept as car / two_wheeler / auto / bus / truck
    d               drop the vehicle's flagged frames
    f               boxes wrong -> needs manual fix (listed in review/fix_list.txt)
    n / RIGHT       next vehicle (no decision)      p / LEFT   previous vehicle
    q / ESC         save and quit (decisions are applied on exit)

Example:
    python scripts/review_vehicles.py --data data/processed/np1
    python scripts/review_vehicles.py --data data/processed/np1 --apply-only
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import pandas as pd

from anpr.data.autolabel_pipeline import read_image
from anpr.data.review import (
    ReviewDecision,
    ReviewGroup,
    apply_decisions,
    build_review_groups,
    load_decisions,
    save_decisions,
)
from anpr.data.split import SPLIT_NAMES
from anpr.data.yolo_io import write_split_lists
from anpr.utils.viz import make_contact_sheet

WINDOW = "ANPR vehicle review"
CLASS_KEYS: Dict[str, str] = {
    "c": "car",
    "w": "two_wheeler",
    "a": "auto",
    "b": "bus",
    "t": "truck",
}
# cv2.waitKeyEx codes for arrow keys (Windows / GTK).
LEFT_KEYS = {2424832, 65361}
RIGHT_KEYS = {2555904, 65363}
FOOTER = [
    "ENTER/SPACE accept suggested | c car  w two_wheeler  a auto  b bus  t truck",
    "d drop | f needs box fix | n/RIGHT next  p/LEFT prev | q/ESC save & quit",
]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--data",
        type=Path,
        default=Path("data/processed/np1"),
        help="Master dataset folder produced by autolabel_vehicles.py.",
    )
    p.add_argument(
        "--splits",
        nargs="+",
        default=list(SPLIT_NAMES),
        choices=SPLIT_NAMES,
        help="Splits to review, in this order (test first).",
    )
    p.add_argument(
        "--classes",
        nargs="+",
        default=None,
        help="Only review vehicles whose suggested class is one of these (e.g. car truck).",
    )
    p.add_argument("--max-frames", type=int, default=6, help="Frames shown per vehicle.")
    p.add_argument("--apply-only", action="store_true", help="Skip the UI; just apply.")
    p.add_argument(
        "--exclude-undecided",
        action="store_true",
        help="Leave still-undecided review frames out of the rebuilt splits.",
    )
    return p.parse_args()


def _sample(ids: List[str], k: int) -> List[str]:
    """Evenly sample up to ``k`` ids, keeping first and last."""
    if len(ids) <= k:
        return ids
    idx = np.linspace(0, len(ids) - 1, k).round().astype(int)
    return [ids[i] for i in idx]


def render_group(
    data_dir: Path,
    group: ReviewGroup,
    tiers: Dict[str, str],
    position: str,
    current: Optional[ReviewDecision],
    max_frames: int,
) -> np.ndarray:
    """Build the contact sheet shown for one vehicle."""
    images = []
    for image_id in _sample(group.flagged_ids, max_frames):
        overlay = data_dir / "review" / tiers[image_id] / f"{image_id}.jpg"
        img = read_image(overlay)
        if img is None:  # fall back to the raw image if the overlay is missing
            raw = next((data_dir / "images").glob(f"{image_id}.*"), None)
            img = read_image(raw) if raw else None
        if img is not None:
            images.append(img)
    reasons = ", ".join(f"{k} x{v}" for k, v in group.reasons.items())
    decided = f"{current.action} {current.owner_class}".strip() if current else "-"
    header = [
        f"{position}  {group.key}   split={group.split}   "
        f"flagged {len(group.flagged_ids)}/{len(group.all_ids)} frames",
        f"reasons: {reasons}",
        f"suggested: {group.suggested_class or 'none'}   current decision: {decided}",
    ]
    if group.flagged_with_owner == 0:
        header.append(
            "WARNING: no plate-owner box in flagged frames -> usually f (fix) or d (drop)"
        )
    return make_contact_sheet(images, header, FOOTER)


def decision_for_key(key: int, group: ReviewGroup) -> Optional[ReviewDecision]:
    """Translate a key press into a decision (None if the key is not a decision key)."""
    char = chr(key).lower() if 0 <= key < 256 else ""
    if key in (13, 32) and group.suggested_class:
        return ReviewDecision("accept", group.suggested_class)
    if char in CLASS_KEYS:
        return ReviewDecision("accept", CLASS_KEYS[char])
    if char == "d":
        return ReviewDecision("drop")
    if char == "f":
        return ReviewDecision("fix")
    return None


def run_ui(
    data_dir: Path,
    groups: List[ReviewGroup],
    tiers: Dict[str, str],
    decisions: Dict[str, ReviewDecision],
    decisions_path: Path,
    max_frames: int,
) -> None:
    """Run the OpenCV review loop, saving after every decision."""
    undecided = [i for i, g in enumerate(groups) if g.key not in decisions]
    i = undecided[0] if undecided else 0
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    while 0 <= i < len(groups):
        group = groups[i]
        position = f"[{i + 1}/{len(groups)}  decided {len(decisions)}]"
        sheet = render_group(
            data_dir, group, tiers, position, decisions.get(group.key), max_frames
        )
        cv2.imshow(WINDOW, sheet)
        key = cv2.waitKeyEx(0)
        if key in (27, ord("q"), -1) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
        decision = decision_for_key(key, group)
        if decision is not None:
            decisions[group.key] = decision
            save_decisions(decisions_path, decisions)
            i += 1
        elif key in RIGHT_KEYS or key == ord("n"):
            i += 1
        elif key in LEFT_KEYS or key == ord("p"):
            i = max(0, i - 1)
    cv2.destroyAllWindows()


def rebuild_splits(data_dir: Path, manifest: pd.DataFrame, include_undecided: bool) -> None:
    """Rewrite ``splits/*.txt`` from the reviewed manifest, keeping split assignments."""
    keep = {"accept", "review"} if include_undecided else {"accept"}
    image_files = {p.stem: p for p in (data_dir / "images").iterdir()}
    write_split_lists(
        data_dir / "splits",
        {
            name: [
                image_files[i]
                for i in manifest.loc[
                    (manifest["split"] == name) & manifest["tier"].isin(keep), "image_id"
                ]
            ]
            for name in SPLIT_NAMES
        },
    )


def main() -> None:
    """Review flagged vehicles, apply decisions and rebuild the split lists."""
    args = parse_args()
    data_dir: Path = args.data
    manifest = pd.read_csv(data_dir / "manifest_splits.csv", keep_default_na=False)
    tiers = dict(zip(manifest["image_id"], manifest["tier"]))
    groups = [
        g
        for g in build_review_groups(manifest)
        if g.split in args.splits and (args.classes is None or g.suggested_class in args.classes)
    ]
    decisions_path = data_dir / "review_decisions.json"
    decisions = load_decisions(decisions_path)
    print(f"{len(groups)} vehicles to review, {len(decisions)} already decided.")

    if not args.apply_only:
        run_ui(data_dir, groups, tiers, decisions, decisions_path, args.max_frames)

    reviewed = apply_decisions(data_dir, manifest, decisions)
    reviewed.to_csv(data_dir / "manifest_reviewed.csv", index=False)
    rebuild_splits(data_dir, reviewed, include_undecided=not args.exclude_undecided)

    fix_paths = reviewed.loc[reviewed["tier"] == "fix", "src_path"].tolist()
    (data_dir / "review").mkdir(exist_ok=True)
    (data_dir / "review" / "fix_list.txt").write_text("\n".join(fix_paths), encoding="utf-8")

    print(
        "\nDecisions:", pd.Series([d.action for d in decisions.values()]).value_counts().to_dict()
    )
    print(pd.crosstab(reviewed["split"], reviewed["tier"], margins=True))
    print(f"\nFrames needing manual box fixes: {len(fix_paths)} -> review/fix_list.txt")


if __name__ == "__main__":
    main()
