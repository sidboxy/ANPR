# 01 · Overview

## Problem

The input is a fixed traffic camera: a 4K video (3840 × 2160, 60 FPS). The system must:

1. find every car in every frame;
2. find each car's number plate;
3. read the plate text;
4. report each vehicle that passes **once**, with the plate text it is most confident about.

Outputs: an annotated video, a per-frame JSONL file (boxes, readings, track ids), a CSV with
one row per car track and a CSV with one row per distinct plate.

**Scope.** Cars. The master dataset keeps the full vehicle taxonomy (car, two-wheeler, auto,
bus, truck), so other classes can be added without relabelling. A region-of-interest filter and
a results UI are not part of this submission.

## Results

| Area | Result | Measured on | Source |
|---|---|---|---|
| Detector (RF-DETR-S, TensorRT FP16) | mAP50-95 **0.928**; plate AP **0.862**; plate image recall **99.1%**; 18 ms/image | 215 held-out test images (433 boxes) | `reports/model_eval_trt_preresize/` |
| Plate reader (SVTRv2-T fine-tuned, TensorRT FP16) | **91.8%** exact; CER 1.5%; 0.83 ms/plate at batch 16 | 722 human-checked test crops | `reports/ocr_eval/` |
| Whole system, unseen 4K UK video | **80.7%** of readable vehicles reported exactly right (25/31); precision 61% (75.8% when only valid-format plates are reported) | 61 tracked vehicles, 31 readable, blind ground truth | `reports/video_eval/` |
| Throughput, 4K, end to end | **12.0 FPS** with plate reading; 19.6 FPS for detection only; 7.4 FPS for the sequential baseline | 3,600 frames | `results/<video>/summary.json` |

The video result is the most meaningful one: the footage, the country (UK plates) and the
camera are all different from the Indian close-up photographs the models were trained on.

## The project in fourteen steps

Each step solved a problem the previous step exposed.

| # | Step | Outcome | Guide |
|---|---|---|---|
| 1 | Find an open dataset with plate text | None has Indian vehicles with both vehicle boxes and plate text. NP_1 has the text, so vehicle boxes had to be created | [04](04-data.md#1-dataset-search-and-choice) |
| 2 | Label vehicles with two pretrained detectors | YOLO11x + RT-DETR-x, fused with WBF; uncertain images flagged, not trusted | [04](04-data.md#2-vehicle-auto-labelling) |
| 3 | Review per vehicle, clean, split by plate | 421 flagged frames → 198 decisions; 900 small background cars painted out; 0 plates in two splits | [04](04-data.md#3-human-review-one-decision-per-vehicle) |
| 4 | Analyse the data | Every car is a large close-up; 25.9% of plates are under 80 px wide | [04](04-data.md#5-data-analysis) |
| 5 | Train a transformer and a CNN detector | RF-DETR-S 0.929 vs YOLO11s 0.914 mAP50-95 on the test split | [05](05-detection-models.md) |
| 6 | Run on 4K traffic: plates not found | Whole-frame RF-DETR finds a plate in 5.1% of frames | [05](05-detection-models.md#4-testing-on-real-traffic-whole-frame-detection-fails-on-plates) |
| 7 | Use the same model twice | Cars on the frame, plates in full-resolution car crops: 94.8% of frames | [05](05-detection-models.md#5-the-fix-two-stage-inference-with-one-model) |
| 8 | Make it fast on a laptop GPU | TensorRT, NVDEC, CUDA graphs, two lanes, NVENC process: 19.6 FPS for detection | [07](07-video-pipeline.md) |
| 9 | Build an OCR dataset | NP_1 + Vietnamese CarLongPlate crops, split by plate, audited | [04](04-data.md#7-ocr-dataset) |
| 10 | Create CarLongPlate text safely | PaddleOCR proposals, confirmation across views, human review | [04](04-data.md#8-ocr-ground-truth-for-carlongplate) |
| 11 | Compare OCR approaches | Fine-tuned SVTRv2-T: 91.8% exact, ahead of PaddleOCR, EasyOCR and our CRNN | [06](06-ocr-models.md) |
| 12 | Read plates inside the GPU pipeline | A third CUDA graph per lane; an fp16 crop-coordinate bug found and fixed | [07](07-video-pipeline.md#8-ocr-inside-the-pipeline) |
| 13 | Track cars and vote per car | One plate per vehicle; UK format rules for the UK video | [08](08-tracking-and-voting.md) |
| 14 | Measure the system on an unseen video | 80.7% per-vehicle accuracy with blind ground truth | [09](09-evaluation.md#3-end-to-end-unseen-video) |

## Requirement traceability (Bosch brief)

| Requirement | What the project delivers | Documentation |
|---|---|---|
| 1. Open-source ANPR dataset | NP_1 (Indian plates, human plate text in every annotation) for detection and OCR; CarLongPlate (Vietnamese) added for OCR | [04](04-data.md), [ADR-0001](adr/0001-np1-with-auto-labelled-vehicles.md) |
| 2. Models suited to the task | RF-DETR-S vs YOLO11s; EasyOCR, PaddleOCR, CRNN, SVTRv2-T | [05](05-detection-models.md), [06](06-ocr-models.md), ADR-0003, ADR-0007 |
| 3. Train and test | Fine-tuning on leakage-free splits; held-out test splits; an unseen video | [05](05-detection-models.md), [06](06-ocr-models.md), [09](09-evaluation.md) |
| 4a. Evaluation: data analysis | Inventory, label quality, box geometry, plate text, character balance, split balance | [04](04-data.md#5-data-analysis) |
| 4b. Evaluation: model architecture | Each architecture, why it was chosen or rejected, and how it behaves on real data | [03](03-architecture.md), [05](05-detection-models.md), [06](06-ocr-models.md) |
| 4c. Evaluation: performance metrics | COCO AP, P/R/F1, plate recall, latency; exact match, CER; per-vehicle video accuracy; FPS | [09](09-evaluation.md), [07](07-video-pipeline.md) |
| 5. Code quality | Installable package; PEP 8 via ruff; Google docstrings on every public API; pure logic separated from I/O; 194 tests | [10](10-code-quality-and-testing.md), [api/](api/README.md), [CONTRIBUTING](../CONTRIBUTING.md) |
| 6. Detailed documentation | These guides, ten ADRs, a generated API and CLI reference, and the HTML design report | this folder |

## Constraints that shaped the design

- **One laptop GPU:** RTX 2050, 4 GB. It drives the model sizes, the batch sizes and the
  choice of RF-DETR-*S*.
- **Windows (WDDM driver):** kernel launches are expensive and TensorRT enqueues blocked the
  CPU. Hence the CUDA graphs ([07](07-video-pipeline.md)).
- **Shared laptop power budget:** while the GPU is busy, the CPU runs at about a third of its
  speed. Decoding and encoding therefore moved to the GPU's hardware units (NVDEC, NVENC).
- **Plate-only data:** vehicle boxes had to be created ([04](04-data.md)).
- **Five days:** every step is a script with cached intermediate results, so any change
  can be re-run end to end.
