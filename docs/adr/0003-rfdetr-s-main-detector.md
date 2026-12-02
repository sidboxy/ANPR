# ADR-0003: RF-DETR-S as the main detector, YOLO11s as baseline

- **Status:** Accepted
- **Date:** 28 Nov 2026

## Context

One detector must find cars and plates on a 4 GB laptop GPU and be usable in a commercial
setting. The training set is small (1,096 images) and every car in it is large.

## Decision

Fine-tune **RF-DETR-S** (DINOv2 backbone, deformable decoder, one-to-one matching, no NMS) as
the main model, and **YOLO11s** on the same split as a CNN baseline. Score both with one shared
COCO evaluator.

## Alternatives considered

- YOLO11 only: AGPL-3.0, and its per-class NMS produced duplicate car/truck boxes during
  labelling.
- Larger RF-DETR or RT-DETR-x: do not train comfortably in 4 GB.
- YOLO11n: speed was not the bottleneck; TensorRT solves speed.

## Consequences

- RF-DETR-S wins on the test split (0.929 vs 0.914 mAP50-95, plate AP 0.865 vs 0.852),
  mostly through tighter boxes, and early-stops after 19 epochs.
- The deployed path is Apache-2.0 only.
- RF-DETR's single stride-16 feature map and narrow scale augmentation make it miss small
  plates on whole frames, which led to ADR-0004.
- Details: [05](../05-detection-models.md), [09](../09-evaluation.md#1-detector).
