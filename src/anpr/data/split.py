"""Leakage-free, grouped and stratified train/val/test splitting.

Video frames and repeated listings show the *same* vehicle many times. A random image-level
split would put near-duplicates in train and test and inflate every metric, so all images
sharing a group key (the plate number) are kept in the same split.
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

SPLIT_NAMES: Tuple[str, str, str] = ("train", "val", "test")


def vehicle_group_key(plate_text: str, plate_valid: bool, image_id: str) -> str:
    """Return the key that identifies one physical vehicle across images.

    A valid plate number identifies the vehicle; images with unusable transcriptions are
    treated as their own singleton group.
    """
    return f"plate:{plate_text}" if plate_valid else f"image:{image_id}"


@dataclass(frozen=True)
class SplitItem:
    """An item to split.

    Attributes:
        item_id: Unique id (e.g. image id).
        group: Items with the same group always land in the same split.
        stratum: Items are split separately per stratum (e.g. data source) so every split has
            a similar mix.
    """

    item_id: str
    group: str
    stratum: str = "all"


def grouped_split(
    items: Sequence[SplitItem],
    ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 42,
) -> Dict[str, str]:
    """Assign each item to ``train``/``val``/``test`` without splitting any group.

    Within each stratum, groups are shuffled deterministically and assigned greedily to the
    split that is furthest below its target share of images.

    Args:
        items: Items to split.
        ratios: Target fractions for train, val and test; must sum to 1.
        seed: Random seed for reproducibility.

    Returns:
        Mapping item_id -> split name.

    Raises:
        ValueError: If the ratios are invalid or item ids are not unique.
    """
    if len(ratios) != 3 or any(r < 0 for r in ratios) or abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"ratios must be three non-negative numbers summing to 1, got {ratios}")
    if len({it.item_id for it in items}) != len(items):
        raise ValueError("item_id values must be unique")

    rng = random.Random(seed)
    by_stratum: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
    for it in items:
        by_stratum[it.stratum][it.group].append(it.item_id)

    assignment: Dict[str, str] = {}
    for stratum in sorted(by_stratum):
        groups = sorted(by_stratum[stratum].items())
        rng.shuffle(groups)
        # Place large groups first so they do not overshoot a small split late in the process.
        groups.sort(key=lambda g: len(g[1]), reverse=True)
        total = sum(len(ids) for _, ids in groups)
        counts = dict.fromkeys(SPLIT_NAMES, 0)
        for _, ids in groups:
            deficits = {
                name: ratio * total - counts[name]
                for name, ratio in zip(SPLIT_NAMES, ratios)
                if ratio > 0
            }
            target = max(deficits, key=lambda name: deficits[name])
            counts[target] += len(ids)
            assignment.update(dict.fromkeys(ids, target))
    return assignment
