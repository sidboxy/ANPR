# 02 · Getting started

## Requirements

| Item | Used here | Notes |
|---|---|---|
| OS | Windows 11 | The code is OS-independent. Windows-specific behaviour (WDDM) is described in [07](07-video-pipeline.md) |
| GPU | NVIDIA RTX 2050, 4 GB | Any CUDA 12 GPU. TensorRT engines must be rebuilt per GPU |
| Driver | 552.27 (CUDA 12.4) | Needs `tensorrt-cu12`. The default `tensorrt` wheel needs CUDA 13 (driver ≥ 580) |
| Disk | ~3 GB for data, weights and results | Raw data under `data/raw/` is read-only |

## Environments

Two Python environments, because the OCR baselines and the training stack need incompatible
torch versions.

| Name | Python | Used for | Key packages |
|---|---|---|---|
| **py3.9** (global) | 3.9 | Data pipeline, auto-labelling, analysis, PaddleOCR/EasyOCR, tests, docs | torch 2.0.1+cu118, ultralytics 8.3.58, paddleocr, easyocr, pandas, opencv |
| **py3.12** (venv) | 3.12 | RF-DETR and OCR training, TensorRT export, GPU pipeline | torch 2.6+cu124, rfdetr 1.12.1, ultralytics 8.4, tensorrt-cu12 10.x, PyNvVideoCodec 2.2.4 |

```bash
# py3.9: package + dev tools
pip install -e ".[dev]"

# py3.12: package + training extras + TensorRT for CUDA 12 drivers + NVDEC/NVENC bindings
python -m venv C:/Users/<you>/venvs/anpr312
C:/Users/<you>/venvs/anpr312/Scripts/activate
pip install torch==2.6.* --index-url https://download.pytorch.org/whl/cu124
pip install -e ".[train]" "tensorrt-cu12<11" PyNvVideoCodec
```

On Windows, set `PYTHONIOENCODING=utf-8` when training RF-DETR. Its progress tables use
characters the default cp1252 console cannot print.

## Repository layout

```text
src/anpr/            installable package (pip install -e .)
scripts/             one CLI per pipeline step (see docs/api/cli.md)
tests/               pytest suite (most tests need no GPU or weights)
data/raw/            source data, read-only: NP_1, CarLongPlate archive, test video
data/processed/      every derived dataset, rebuilt by scripts
data/review/         human decisions: review labels, label corrections, video ground truth
runs/                training runs (metrics, logs, checkpoints)
weights/             pretrained weights and exported TensorRT engines
reports/             evaluation outputs (Markdown, CSV, JSON, figures)
results/             video runs (annotated MP4, JSONL, CSV, summary)
docs/                this documentation, the API reference and the HTML report
```

## Quick start: run the finished system

```bash
# (py3.12) build the engines once per machine
python scripts/export_trt.py --checkpoint runs/rfdetr/small/checkpoint_best_total.pth
python scripts/export_ocr_trt.py --checkpoint runs/ocr/svtrv2_t/best.pt

# (py3.12) detect, read and track on the test video (defaults point at data/raw/videos/)
python scripts/run_pipeline.py --lanes 2 --region GB
```

Outputs in `results/<video>/`:

| File | Content |
|---|---|
| `<video>_pipeline_…_ocr.mp4` | 1080p annotated video: `#track PLATE` per car |
| `<video>_pipeline_…_ocr.jsonl` | One JSON line per frame: car and plate boxes, readings, track ids |
| `<video>_pipeline_…_ocr_tracks.csv` | One row per car track: voted plate, support, best single reading, frame span |
| `<video>_pipeline_…_ocr_plates.csv` | One row per distinct plate (a car whose track broke during an occlusion is merged) |
| `summary.json`, `summary.md` | Throughput, GPU use and detection statistics of every run on this video |

Useful options: `--no-ocr` (detection only), `--no-video` (measure inference only),
`--max-frames N`, `--lanes 1`, `--no-cuda-graphs`, `--encoder cpu`, `--decoder opencv`. All
options are listed in the [CLI reference](api/cli.md#run_pipeline).

## Reproduce every result, in order

| Step | Command | Env | Output |
|---|---|---|---|
| Auto-label vehicles | `python scripts/autolabel_vehicles.py --src data/raw/NP_1` | 3.9 | `data/processed/np1` |
| Grouped split | `python scripts/make_splits.py --data data/processed/np1 --tiers accept review` | 3.9 | `np1/splits` |
| Per-vehicle review *(interactive)* | `python scripts/review_vehicles.py --data data/processed/np1` | 3.9 | `np1/review_decisions.json` |
| Car-only subset | `python scripts/make_car_subset.py` | 3.9 | `data/processed/np1_car` |
| Clean background cars | `python scripts/clean_car_dataset.py --remove-inside` | 3.9 | `data/processed/np1_car_clean` |
| Data analysis | `python scripts/analyze_dataset.py --data data/processed/np1_car_clean --out reports/data_analysis_car_clean` | 3.9 | `reports/data_analysis_car_clean` |
| COCO export | `python scripts/export_coco.py` | 3.9 | `data/processed/np1_car_coco` |
| Train detectors | `python scripts/train_rfdetr.py`; `python scripts/train_yolo.py` | 3.12 | `runs/rfdetr/small`, `runs/yolo/yolo11s` |
| Evaluate detectors | `python scripts/evaluate_detectors.py --yolo runs/yolo/yolo11s/weights/best.pt --rfdetr runs/rfdetr/small/checkpoint_best_total.pth` | 3.12 | `reports/model_eval` |
| Export detector | `python scripts/export_trt.py --checkpoint runs/rfdetr/small/checkpoint_best_total.pth` | 3.12 | `weights/export/rfdetr_small_fp16` |
| Whole-frame vs two-stage on video | `python scripts/infer_video.py --rfdetr <ckpt> [--two-stage --vehicle-source self]` | 3.12 | `results/<video>` |
| Plate crops | `python scripts/build_plate_crops.py` | 3.9 | `data/processed/ocr` |
| Pseudo-labels | `python scripts/pseudo_label_plates.py` | 3.9 | `ocr/pseudo_labels.csv` |
| OCR review page *(interactive)* | `python scripts/make_ocr_review.py` | 3.9 | `ocr/review.html` → `data/review/ocr_review_labels.csv` |
| OCR dataset | `python scripts/apply_ocr_review.py` | 3.9 | `ocr/manifest_ocr.csv` |
| Train OCR | `python scripts/train_ocr.py --model svtrv2 --name svtrv2_t --epochs 30` (also `crnn`, `--sources np1`) | 3.12 | `runs/ocr/<name>` |
| Evaluate OCR | `python scripts/evaluate_ocr.py --engine …` (see [06](06-ocr-models.md#8-reproduce)) | both | `reports/ocr_eval` |
| Export OCR | `python scripts/export_ocr_trt.py --checkpoint runs/ocr/svtrv2_t/best.pt` | 3.12 | `weights/export/ocr_svtrv2_t_fp16` |
| Full pipeline | `python scripts/run_pipeline.py --lanes 2` | 3.12 | `results/<video>` |
| Video ground truth *(interactive)* | `python scripts/make_video_review.py --run <run>.jsonl`, then `python scripts/evaluate_video.py --build-gt` | 3.9 | `data/review/video_gt/<video>` |
| Score a video run | `python scripts/evaluate_video.py --run <run>.jsonl` | 3.9 | `reports/video_eval` |
| Documentation | `python scripts/build_api_docs.py`; `python scripts/build_report.py` | 3.9 | `docs/api`, `docs/report` |

The three interactive steps (vehicle review, OCR review, video ground truth) store their
decisions in files under `data/`. Every later step re-applies them, so the pipeline
reproduces without repeating the human work.

## Quality gate

```bash
python -m ruff check src scripts tests
python -m ruff format --check src scripts tests
python -m pytest
```

See [Code quality and testing](10-code-quality-and-testing.md) and
[CONTRIBUTING](../CONTRIBUTING.md).
