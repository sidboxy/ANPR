# ADR-0004: Run the same fine-tuned detector twice: frame → cars, car crops → plates

- **Status:** Accepted
- **Date:** 28 Nov 2026

## Context

On the 4K test video, whole-frame RF-DETR-S found a plate in only 5.1% of frames: plates
shrink to about 40 px at the 512 px input, far below the training range (median 146 px).
Training images are close-ups of one car.

## Decision

Stage 1 runs the fine-tuned RF-DETR-S on the whole frame and keeps car boxes. Cars at least
300 px wide are cropped from the **full-resolution** frame with 10% padding, and the **same
model** runs on all crops in one batch, keeping plate boxes whose centre lies inside their car.
This is the project owner's design: one model, trained only on our data.

## Alternatives considered

- COCO YOLO11s for stage 1: finds about 21 cars per frame instead of 4 and about 40% more
  plates, but needs a second model and was 72% slower (504 vs 293 ms). Kept as
  `--vehicle-source coco`.
- Higher input resolution or tiling: GPU cost grows with the whole frame instead of with the
  cars.
- Retraining with wide scale augmentation: the right long-term fix, but needs new data.

## Consequences

- Frames with a plate: 5.1% → 94.8%; plates per frame 0.05 → 1.95, with no retraining.
- Stage 1 misses distant cars and vans that were never in the training data.
- About 70% of GPU time is now stage 2 (see ADR-0005).
- Details: [05 §5](../05-detection-models.md#5-the-fix-two-stage-inference-with-one-model).
