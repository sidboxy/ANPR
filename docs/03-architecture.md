# 03 · Architecture

This page describes the system at three levels: the offline/online context, the package
structure, and the runtime view of the video pipeline. The decisions behind it are recorded in
[ADRs](adr/README.md).

## 1. Context: offline build, online inference

```mermaid
flowchart LR
  subgraph OFFLINE["Offline: build data and models"]
    NP1[(NP_1<br/>plate boxes + text)] --> AL[Auto-label vehicles<br/>YOLO11x + RT-DETR-x, WBF]
    AL --> RV[Per-vehicle review]
    RV --> CL[Car subset, clean,<br/>grouped split]
    CL --> TD[Train RF-DETR-S<br/>YOLO11s baseline]
    NP1 --> PC[Plate crops]
    CLP[(CarLongPlate<br/>plate boxes only)] --> PC
    PC --> PL[PaddleOCR proposals<br/>+ human review]
    PL --> TO[Fine-tune SVTRv2-T<br/>vs EasyOCR, PaddleOCR, CRNN]
    TD --> EX[TensorRT FP16 engines]
    TO --> EX
  end
  subgraph ONLINE["Online: every 4K frame"]
    V[4K video] --> D[NVDEC decode]
    D --> S1[Stage 1: RF-DETR-S<br/>whole frame → cars]
    S1 --> S2[Stage 2: same RF-DETR-S<br/>full-res car crops → plates]
    S2 --> R[SVTRv2-T<br/>all plates, one batch]
    R --> T[Track cars, vote per car,<br/>plate-format rules]
    T --> O[NVENC video,<br/>JSONL, CSV]
  end
  EX -. loaded at start-up .-> S1
  EX -.-> S2
  EX -.-> R
```

The same fine-tuned RF-DETR-S runs **twice** per frame, first for cars and then for plates.
The training images are close-ups, so the detector is shown close-ups: full-resolution car
crops ([05](05-detection-models.md), [ADR-0004](adr/0004-two-stage-same-model-inference.md)).

## 2. Package structure

```text
src/anpr/
├── classes.py            class taxonomy; COCO id → project class
├── geometry.py           IoU, containment, class-agnostic Weighted Boxes Fusion
├── data/                 detection data pipeline (pure logic + orchestration)
│   ├── voc.py              Pascal-VOC parsing, image pairing
│   ├── plate_text.py       plate normalisation, validation, IN/VN/GB format rules
│   ├── autolabel.py        tier decision (pure)
│   ├── autolabel_pipeline.py  orchestration: caching, size checks, export, overlays
│   ├── review.py           per-vehicle grouping and idempotent application of decisions
│   ├── subset.py, clean.py single-class subset; removal/painting of background cars
│   ├── split.py            grouped, stratified, deterministic split
│   ├── yolo_io.py, coco_export.py   label formats
│   └── analysis.py         EDA tables as pure functions of the manifest
├── detection/            pretrained.py (labelling), trained.py (YOLO / RF-DETR / TensorRT wrappers)
├── inference/
│   ├── two_stage.py        stage-1 car source, padded crops, plate-inside-car filter, de-dup
│   ├── video.py            sequential reference loop and run statistics
│   ├── trt_runner.py       TensorRT engine, lanes, CUDA graphs, RF-DETR output decoding
│   ├── gpu_ops.py          NV12→RGB, resize/normalise, exact bilinear crops, blocking waits
│   ├── gpu_pipeline.py     decode thread, lanes, fused graphs, bounded queues
│   └── encoder_process.py  separate process: reorder, track, vote, draw, NVENC, CSV
├── recognition/          OCR
│   ├── crops.py, dataset.py, data.py   crops, final dataset and audit, training data + augmentation
│   ├── pseudo_label.py, engines.py     label proposals; PaddleOCR / EasyOCR adapters
│   ├── codec.py, models.py             CTC codec; CRNN, SVTRv2 wrapper, checkpoint recogniser
│   ├── metrics.py, evaluation.py       edit distance, CER, slices, reports
│   ├── trt_ocr.py                      TensorRT recogniser (evaluation wrapper + pipeline lane)
│   ├── voting.py                       per-track weighted vote
│   └── third_party/openocr/            vendored SVTRv2 model code (Apache-2.0, unmodified)
├── tracking/             iou_tracker.py, plate_tracker.py
├── evaluation/           metrics.py (detection), video_benchmark.py (end to end)
└── utils/                plots.py, viz.py, report.py
```

The full reference, with every class and function, is in [`api/`](api/README.md).

### Layering rules

| Layer | May depend on | Examples |
|---|---|---|
| Pure logic | standard library, numpy, pandas | `geometry`, `autolabel`, `split`, `clean`, `voting`, `iou_tracker`, `video_benchmark.score_run` |
| Model adapters | pure logic + a framework, imported lazily inside the class | `detection.trained`, `recognition.engines`, `recognition.models` |
| Runtime | adapters + CUDA / TensorRT | `inference.trt_runner`, `inference.gpu_pipeline` |
| Scripts | everything; argument parsing and file paths only | `scripts/*.py` |

Decisions (which box owns a plate, which tier an image gets, which split a plate goes to,
which string wins a vote) are therefore unit-testable without GPUs, weights or files.

## 3. Interfaces that make components interchangeable

| Role | Interface | Implementations |
|---|---|---|
| Detector | `name`; `predict(image_bgr, conf) -> List[Prediction]` (pixel `xyxy`, class id, score) | `UltralyticsDetector`, `RfdetrDetector` (PyTorch or `.trt`), `TrtDetector`, `TwoStageDetector` |
| Stage-1 vehicle source | `predict(image, conf)` → objects with `box`, `score` | `FineTunedVehicleSource` (our model's car class), `PretrainedVehicleDetector` (COCO) |
| Plate recogniser | `recognize(crops_bgr) -> List[EngineReading]` (text, confidence) | `PaddleOcrRecognizer`, `EasyOcrRecognizer`, `CheckpointRecognizer` (CRNN / SVTRv2), `TrtRecognizer` |
| Configuration | frozen or plain dataclasses with documented defaults | `TierConfig`, `CleanConfig`, `TwoStageConfig`, `PipelineConfig`, `AugmentConfig` |

Because of these interfaces, one evaluation script scores every detector, one scores every OCR
engine, and the sequential video loop runs any detector unchanged.

## 4. Runtime view of the video pipeline

```mermaid
flowchart LR
  subgraph DEC["Decode thread"]
    N[NVDEC → NV12] --> K[fused NV12→RGB kernel] --> RING[(GPU frame ring)]
  end
  subgraph LANES["Lane threads × 2 (own CUDA stream each)"]
    G1[graph: stage 1<br/>resize, normalise, engine] --> H[host: car boxes →<br/>crop boxes]
    H --> G2[graph: stage 2<br/>crop all cars, engine]
    G2 --> G3[graph: OCR<br/>crop all plates, SVTRv2-T]
    G1 --> GD[graph: display<br/>downscale to 1080p]
  end
  subgraph ENC["Encoder process"]
    RO[reorder by frame] --> TR[IoU tracker] --> VO[vote per car] --> DR[draw] --> NV[NVENC H.264 → MP4]
    VO --> CSV[_tracks.csv, _plates.csv]
  end
  RING --> G1
  GD -- pinned shared memory --> RO
  G3 -- readings --> RO
```

- Every arrow between workers is a **bounded queue**, so no stage can run ahead and exhaust
  4 GB of GPU memory.
- **Threads only enqueue GPU work and then sleep** on blocking CUDA events. CPU-heavy work runs
  in a separate process, so it cannot take Python's GIL from the threads that feed the GPU.
- **Results match the sequential reference:** both paths share the per-frame logic
  (`select_crops`, `collect_plates`, `plates_for_vehicle`).

Details and measurements: [07 · Video pipeline](07-video-pipeline.md).

## 5. Data artefacts

| Artefact | Produced by | Consumed by |
|---|---|---|
| `data/processed/np1/manifest.csv` | `autolabel_vehicles.py` | review, subset, splits, OCR crops |
| `data/processed/np1_car_clean/` (YOLO) | `clean_car_dataset.py` | `train_yolo.py`, `export_coco.py` |
| `data/processed/np1_car_coco/` (COCO) | `export_coco.py` | `train_rfdetr.py`, `evaluate_detectors.py` |
| `data/processed/ocr/manifest_ocr.csv` | `apply_ocr_review.py` | `train_ocr.py`, `evaluate_ocr.py` |
| `weights/export/*/*.trt` + JSON sidecar | `export_trt.py`, `export_ocr_trt.py` | `run_pipeline.py`, evaluations |
| `results/<video>/<run>.jsonl` | `run_pipeline.py` | `make_video_review.py`, `evaluate_video.py` |
| `data/review/*` | humans, via review tools | every downstream step |

Each TensorRT engine has a JSON sidecar (input size, normalisation, classes or character set,
batch range). The runtime reads its contract from the sidecar instead of hard-coding it.
