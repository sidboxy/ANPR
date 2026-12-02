from collections import Counter

import pytest

from anpr.data.split import SplitItem, grouped_split


def make_items():
    items = []
    for g in range(60):
        size = 10 if g < 3 else 2  # a few large "video" groups
        for k in range(size):
            items.append(SplitItem(f"g{g}_{k}", f"plate{g}", "video" if g % 2 else "olx"))
    return items


def test_groups_never_span_splits():
    items = make_items()
    assignment = grouped_split(items)
    by_group = {}
    for it in items:
        by_group.setdefault(it.group, set()).add(assignment[it.item_id])
    assert all(len(s) == 1 for s in by_group.values())


def test_ratios_roughly_respected_and_deterministic():
    items = make_items()
    a1, a2 = grouped_split(items, seed=1), grouped_split(items, seed=1)
    assert a1 == a2
    counts = Counter(a1.values())
    assert counts["train"] / len(items) == pytest.approx(0.7, abs=0.08)
    assert counts["val"] > 0 and counts["test"] > 0


def test_invalid_inputs():
    with pytest.raises(ValueError):
        grouped_split([SplitItem("a", "g")], ratios=(0.5, 0.5, 0.5))
    with pytest.raises(ValueError):
        grouped_split([SplitItem("a", "g"), SplitItem("a", "h")])
