# Architecture Decision Records

Each record captures one significant decision: the context that forced it, what was decided, the alternatives that were rejected and the consequences, including the negative ones. Format: Michael Nygard's ADR template. Records are immutable once accepted; a changed decision gets a new record that supersedes the old one.

| ADR | Decision | Status |
|---|---|---|
| [0001](0001-np1-with-auto-labelled-vehicles.md) | Use NP_1 and create vehicle boxes automatically | Accepted |
| [0002](0002-split-grouped-by-plate.md) | Split every dataset by plate text, not by image | Accepted |
| [0003](0003-rfdetr-s-main-detector.md) | RF-DETR-S as the main detector, YOLO11s as baseline | Accepted |
| [0004](0004-two-stage-same-model-inference.md) | Run the same fine-tuned detector twice: frame → cars, car crops → plates | Accepted |
| [0005](0005-tensorrt-gpu-pipeline.md) | TensorRT FP16 in a multi-lane GPU pipeline with NVDEC, CUDA graphs and an NVENC encoder process | Accepted |
| [0006](0006-pseudo-labels-with-confirmation-and-review.md) | Create CarLongPlate text with PaddleOCR proposals, multi-view confirmation and human review | Accepted |
| [0007](0007-svtrv2-t-recogniser.md) | Fine-tuned SVTRv2-T as the plate recogniser | Accepted |
| [0008](0008-read-every-plate-vote-per-car.md) | Read every plate in every frame and decide once per car by weighted vote | Accepted |
| [0009](0009-own-iou-tracker.md) | A small IoU + constant-velocity tracker instead of SORT/ByteTrack | Accepted |
| [0010](0010-per-vehicle-video-benchmark.md) | Evaluate the system per vehicle passage against blind, reusable ground truth | Accepted |

## Template

```markdown
# ADR-NNNN: <decision>
- **Status:** Proposed | Accepted | Superseded by ADR-XXXX
- **Date:** <date>
## Context
## Decision
## Alternatives considered
## Consequences
```
