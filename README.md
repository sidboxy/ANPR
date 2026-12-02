# ANPR: car and number-plate recognition on 4K traffic video

The pipeline finds every car in a traffic video, finds the car's number plate, reads the plate,
and reports each passing vehicle once. Everything runs on one laptop GPU (RTX 2050, 4 GB).

## Documentation

| Start here | What it is |
|---|---|
| [`docs/README.md`](docs/README.md) | Documentation index: 11 guides in reading order (overview, setup, architecture, data, models, pipeline, tracking, evaluation, code quality, roadmap) |
| [`docs/adr/`](docs/adr/README.md) | Architecture Decision Records: why each major design choice was made |
| [`docs/api/`](docs/api/README.md) | API reference for every module, class and function, generated from the docstrings; [CLI reference](docs/api/cli.md) for every script |
| [`docs/report/index.html`](docs/report/index.html) | Interactive design report with charts, images and tables built from the result files |
| [`CONTRIBUTING.md`](CONTRIBUTING.md), [`CHANGELOG.md`](CHANGELOG.md) | Code standards and workflow; change history |

**Design report:** [`docs/report/index.html`](docs/report/index.html)

Open it in a browser. It is the design report for the assessment and covers:

- dataset choice and cleaning;
- every model tried;
- training and evaluation;
- the GPU pipeline;
- the end-to-end test on an unseen video;
- code quality.

Its numbers are generated from the files the pipeline wrote (`python scripts/build_report.py`).

## Results

| | Result | Where measured |
|---|---|---|
| Detector (RF-DETR-S, TensorRT FP16) | mAP50-95 **0.928**, plate AP **0.862**, plate recall **99.1%**, 18 ms/image | 215-image held-out test split |
| Plate reader (SVTRv2-T fine-tuned, TensorRT FP16) | **91.8%** plates exactly right, CER 1.5%, 0.83 ms/plate at batch 16 | 722 human-checked test crops |
| Whole system on an unseen 4K UK video | **80.7%** of readable vehicles reported exactly right; precision 61% (76% when only valid-format plates are reported) | 31 readable vehicles, blind ground truth |
| Throughput, 4K input | **12.0 FPS** with plate reading; 19.6 FPS for detection only; 7.4 FPS for the sequential baseline | 3,600-frame video, end to end |

## How it works

```
4K frame -> NVDEC (GPU decode)
         -> RF-DETR-S on the whole frame          -> car boxes
         -> same RF-DETR-S on full-res car crops  -> plate boxes   (one batch per frame)
         -> SVTRv2-T on all plate crops           -> text          (one batch per frame)
         -> IoU tracker + per-car weighted vote + plate-format rules -> one plate per car
         -> NVENC video, per-frame JSONL, _tracks.csv, _plates.csv
```

Why the detector runs twice: it was trained on close-ups, so on a whole 4K frame the plates are
too small and it finds a plate in only 5% of frames. On full-resolution car crops it finds one in
95% (report section M2).

## Report contents

| Module | Topic | Bosch brief item |
|---|---|---|
| M0 | Overview, the story in 14 steps, requirement traceability | all |
| M1 | Detection data: NP_1, vehicle auto-labelling, review, cleaning, grouped split, data analysis | 1, 4a |
| M2 | RF-DETR-S vs YOLO11s: architecture, training, whole-frame failure, two-stage fix | 2, 3, 4b |
| M3 | Detector evaluation: COCO AP, P/R/F1, plate recall, TensorRT parity | 4c |
| M4 | GPU video pipeline: TensorRT, NVDEC, CUDA graphs, lanes, NVENC; FPS ledger | 4c |
| M5 | OCR data: NP_1 + CarLongPlate crops, split by plate, label audit, character balance | 1, 4a |
| M6 | OCR ground truth: PaddleOCR proposals, multi-view confirmation, human review | 1 |
| M7 | OCR models: EasyOCR, PaddleOCR, CRNN, SVTRv2-T; training recipe | 2, 3, 4b |
| M8 | OCR evaluation and model selection | 4c |
| M9 | OCR inside the GPU pipeline and its cost | 4c |
| M10 | Tracking, voting, IN/VN/GB plate-format rules | design |
| M11 | End-to-end evaluation on an unseen video | 3, 4c |
| M12 | Code quality, tests, environments, licences, full reproduction | 5 |
| M13 | Limitations and future work | - |
| A | Code reference generated from the docstrings | 5, 6 |

## Repository layout

```
src/anpr/            installable package (pip install -e .)
  classes.py, geometry.py   class taxonomy, box maths, Weighted Boxes Fusion
  data/              VOC parsing, auto-labelling, review, subset, cleaning, split, EDA      (M1)
  detection/         COCO-pretrained and fine-tuned detector wrappers                       (M1-M2)
  inference/         two-stage logic, TensorRT runner, GPU pipeline, encoder process         (M2, M4, M9)
  recognition/       OCR crops, labels, models, codec, metrics, TensorRT OCR, voting         (M5-M10)
  tracking/          IoU tracker, per-car plate aggregation                                 (M10)
  evaluation/        detection metrics, video benchmark                                     (M3, M11)
  utils/             plots, overlays, markdown helpers
scripts/             one command-line entry point per pipeline step
tests/               20 pytest files, 194 test cases (most need no GPU or model weights)
docs/report/         the design report and its generated assets
reports/, results/   evaluation outputs (read by the report)
```

## Setup

There are two environments, because PaddleOCR/EasyOCR and RF-DETR/TensorRT need different
Python and torch versions (report section M12d):

```bash
# Python 3.9: data pipeline, PaddleOCR/EasyOCR, tests, report
pip install -e ".[dev]"

# Python 3.12 venv: RF-DETR + OCR training, TensorRT export, GPU pipeline
pip install -e ".[train]" "tensorrt-cu12<11" PyNvVideoCodec
```

The `tensorrt-cu12` pin is needed for drivers with CUDA 12 (the default `tensorrt` wheel needs
CUDA 13). TensorRT engines are specific to the GPU that built them: run the export scripts on
each new machine.

## Quick start

```bash
# quality gate
python -m ruff check src scripts tests && python -m ruff format --check src scripts tests
python -m pytest

# build the engines once (3.12 env), then run the full pipeline on the test video
python scripts/export_trt.py --checkpoint runs/rfdetr/small/checkpoint_best_total.pth
python scripts/export_ocr_trt.py --checkpoint runs/ocr/svtrv2_t/best.pt
python scripts/run_pipeline.py --lanes 2          # -> results/<video>/

# score a run against the video ground truth, then rebuild the report
python scripts/evaluate_video.py --run results/<video>/<run>_ocr.jsonl
python scripts/build_report.py
```

Report section M12f lists every step in order, from the raw dataset to this report.

## Data and licences

- **NP_1:** Indian plates in Pascal VOC, with the plate text in each annotation. Licence: *to be confirmed*.
- **CarLongPlate:** Vietnamese plates from a public Roboflow archive. Licence unverified.
- **Test video:** third-party footage, used for evaluation only.

The detection and OCR code is Apache-2.0 compatible. Ultralytics (AGPL-3.0) is used only for
the baseline and for offline labelling, so it is not part of the deployed path. Full table in
report section M12e.

The previous developer notes are archived in
[`docs/archive/README_dev_notes.md`](docs/archive/README_dev_notes.md).
