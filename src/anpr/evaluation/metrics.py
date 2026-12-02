"""Detection metrics shared by every model, computed on one COCO ground truth.

* :func:`coco_metrics` - standard COCO AP via pycocotools (overall and per class).
* :func:`threshold_metrics` - precision / recall / F1 at a fixed confidence (what a deployed
  system sees), with greedy one-to-one matching at IoU 0.5.
* :func:`image_recall` - share of images where *every* object of a class is found; for the
  plate this is the fraction of vehicles whose plate reaches the OCR stage.

Detections use the COCO results format: ``{"image_id", "category_id", "bbox": [x, y, w, h],
"score"}`` in pixels.
"""

from __future__ import annotations

import contextlib
import io
from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

import numpy as np

COCO_STAT_NAMES: Tuple[str, ...] = (
    "AP50-95",
    "AP50",
    "AP75",
    "AP_small",
    "AP_medium",
    "AP_large",
    "AR1",
    "AR10",
    "AR100",
    "AR_small",
    "AR_medium",
    "AR_large",
)


def xywh_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """IoU of two ``[x, y, w, h]`` boxes."""
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def coco_metrics(gt: dict, detections: List[dict]) -> Dict[str, Dict[str, float]]:
    """COCO metrics overall (``"all"``) and per category name.

    Returns:
        ``{"all" | category_name: {stat_name: value}}``; values are -1 where undefined
        (e.g. no small objects), as in pycocotools.
    """
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = gt
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(detections) if detections else COCO()
    results: Dict[str, Dict[str, float]] = {}
    groups = [("all", [c["id"] for c in gt["categories"]])] + [
        (c["name"], [c["id"]]) for c in gt["categories"]
    ]
    for name, cat_ids in groups:
        if not detections:
            results[name] = {k: 0.0 for k in COCO_STAT_NAMES}
            continue
        evaluator = COCOeval(coco_gt, coco_dt, "bbox")
        evaluator.params.catIds = cat_ids
        with contextlib.redirect_stdout(io.StringIO()):
            evaluator.evaluate()
            evaluator.accumulate()
            evaluator.summarize()
        results[name] = dict(zip(COCO_STAT_NAMES, map(float, evaluator.stats)))
    return results


def _match(gt: dict, detections: List[dict], conf: float, iou_thr: float):
    """Greedy matching per image and class; yields (category, image, n_gt, tp, fp, matched)."""
    gts: Dict[Tuple[int, int], List[list]] = defaultdict(list)
    for a in gt["annotations"]:
        gts[(a["image_id"], a["category_id"])].append(a["bbox"])
    dets: Dict[Tuple[int, int], List[dict]] = defaultdict(list)
    for d in detections:
        if d["score"] >= conf:
            dets[(d["image_id"], d["category_id"])].append(d)
    for key in set(gts) | set(dets):
        boxes = gts.get(key, [])
        used = [False] * len(boxes)
        tp = fp = 0
        for d in sorted(dets.get(key, []), key=lambda x: -x["score"]):
            ious = [xywh_iou(d["bbox"], g) if not used[i] else -1 for i, g in enumerate(boxes)]
            best = int(np.argmax(ious)) if ious else -1
            if best >= 0 and ious[best] >= iou_thr:
                used[best] = True
                tp += 1
            else:
                fp += 1
        yield key[1], key[0], len(boxes), tp, fp, sum(used)


def threshold_metrics(
    gt: dict, detections: List[dict], conf: float = 0.5, iou_thr: float = 0.5
) -> Dict[str, Dict[str, float]]:
    """Precision, recall and F1 per category name at a confidence threshold."""
    names = {c["id"]: c["name"] for c in gt["categories"]}
    totals = {cid: [0, 0, 0] for cid in names}  # n_gt, tp, fp
    for cat, _, n_gt, tp, fp, _ in _match(gt, detections, conf, iou_thr):
        totals[cat][0] += n_gt
        totals[cat][1] += tp
        totals[cat][2] += fp
    out = {}
    for cid, (n_gt, tp, fp) in totals.items():
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / n_gt if n_gt else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        out[names[cid]] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "tp": tp,
            "fp": fp,
            "fn": n_gt - tp,
        }
    return out


def image_recall(
    gt: dict, detections: List[dict], category: str, conf: float = 0.5, iou_thr: float = 0.5
) -> float:
    """Share of images containing ``category`` in which every such object is detected."""
    cat_id = next(c["id"] for c in gt["categories"] if c["name"] == category)
    found = {}
    for cat, image_id, n_gt, _, _, matched in _match(gt, detections, conf, iou_thr):
        if cat == cat_id and n_gt:
            found[image_id] = matched == n_gt
    return float(np.mean(list(found.values()))) if found else 0.0
