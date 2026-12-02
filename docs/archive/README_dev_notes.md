# ANPR: multi-vehicle detection and Indian number-plate recognition

> Work in progress. This README currently covers **stage 1: dataset preparation and vehicle
> auto-labelling**. Model training, OCR and evaluation sections will be added as they land.

## Repository layout

```
src/anpr/
  classes.py               unified class taxonomy (car, two_wheeler, auto, bus, truck, plate)
  geometry.py              box maths + class-agnostic Weighted Boxes Fusion
  data/
    voc.py                 Pascal-VOC parsing, image pairing, orphan detection
    plate_text.py          Indian plate normalisation / validation (standard + BH series)
    autolabel.py           pure tiering logic: plate-owner assignment, accept/review/reject
    autolabel_pipeline.py  orchestration: caching, size checks, YOLO export, review overlays
    split.py               grouped + stratified, leakage-free splitting
    yolo_io.py             YOLO label / dataset YAML I/O
  detection/pretrained.py  COCO-pretrained Ultralytics wrapper (YOLO11, RT-DETR)
  utils/viz.py             review overlays
scripts/
  autolabel_vehicles.py    CLI: auto-label vehicles in a plate-only dataset
  make_splits.py           CLI: train/val/test split + dataset.yaml
tests/                     pytest unit tests (no GPU / model needed)
```

## Setup

```bash
pip install -e ".[dev]"
pytest            # unit tests
ruff check .      # PEP 8 / pyflakes / docstrings / import order
ruff format .     # formatting
```

## Stage 1: vehicle auto-labelling

The source dataset (NP_1) contains **only licence-plate boxes**, with the plate text stored as
the VOC object name. To train a joint vehicle + plate detector we add vehicle boxes with an
ensemble of two COCO-pretrained detectors:

| Model | Role | Why |
|---|---|---|
| YOLO11x | primary | strong COCO accuracy, tight boxes, fast |
| RT-DETR-x | second opinion | transformer, NMS-free: errors are weakly correlated with YOLO's |

Per image the detections are fused with class-agnostic **Weighted Boxes Fusion**. The
annotated plate is then assigned to the vehicle box that contains it, and the image gets a
quality tier:

* **accept**: both models agree, owner score >= 0.5, plate inside the vehicle.
* **review**: single-model owner, low score, car/truck disagreement, plate outside every
  vehicle, unconfirmed background vehicle, or a suspicious XML image size.
* **reject**: no vehicle detected.

```bash
python scripts/autolabel_vehicles.py --src data/raw/NP_1 --out data/processed/np1
python scripts/make_splits.py --data data/processed/np1 --tiers accept review
```

Outputs: `images/`, `labels/` (YOLO), `manifest.csv`, `summary.json`, `review/<tier>/` overlays,
`cache/` (raw per-model detections; re-tiering with new thresholds needs no re-inference).

### Per-vehicle human review

Flagged frames are reviewed **per vehicle, not per frame**. Video frames and repeat listings of
the same plate are grouped, so 419 flagged frames collapse to 207 decisions. One key press
decides the vehicle, and its class is written to *every* frame of that vehicle, including
already-accepted ones, which keeps labels consistent across views. The test split is shown
first, then val, then train, so evaluation labels are verified before anything else.

```bash
python scripts/review_vehicles.py --data data/processed/np1             # interactive, resumable
python scripts/review_vehicles.py --data data/processed/np1 --apply-only  # re-apply decisions
```

| Key | Action |
|---|---|
| ENTER / SPACE | accept with the suggested (score-weighted majority) class |
| `c` `w` `a` `b` `t` | accept as car / two_wheeler / auto / bus / truck |
| `d` / `f` | drop the frames / boxes wrong, needs manual fix (written to `review/fix_list.txt`) |
| `n` `p`, arrows | navigate; `q` / ESC saves and quits |

Decisions are saved to `review_decisions.json` after every key. Applying them is idempotent:
labels are rebuilt from a pristine `labels_auto/` backup, then `manifest_reviewed.csv` and the
split lists are regenerated. Split assignments never change, so no leakage is introduced.

### Car-only dataset (current scope)

The master dataset keeps every class so that review decisions are made once. The car-only
dataset is a derived view, rebuilt after every review session:

```bash
# review only what matters for cars (car vehicles + "truck" vehicles that may be SUVs)
python scripts/review_vehicles.py --data data/processed/np1 --classes car truck --splits test val
python scripts/make_car_subset.py --src data/processed/np1 --out data/processed/np1_car
python scripts/analyze_dataset.py --data data/processed/np1_car --out reports/data_analysis_car     --title "NP_1 car-only (car + plate)"
```

* Images are included when the plate owner is a car; labels are `0 = car`, `1 = plate`.
* Boxes of other vehicles in those images are removed (they become background), and the number
  removed is reported in `subset_summary.json` and the report.
* The grouped split of the master is kept unchanged.

### Cleaning small background cars

```bash
python scripts/clean_car_dataset.py --src data/processed/np1_car --out data/processed/np1_car_clean
```

Secondary car boxes smaller than 1/3 of the main (plate-owning) car are removed from the labels
and painted grey in the image (`--mode mask`), so no unlabelled car pixels remain. Small boxes
lying mostly inside the main car's box keep their label, because painting them would damage the
main car. `--mode drop` only deletes labels; `--mode keep` is the baseline. Check
`np1_car_clean/preview/` before training.

Browse any dataset with its labels drawn (`--show all|small|changed|review`, `--split`):

```bash
python scripts/view_dataset.py --show small                     # window, 6 images per page
python scripts/view_dataset.py --show all --export reports/viewer  # JPGs for File Explorer
```

### Known limitations of auto-labels

* COCO has no auto-rickshaw class; autos need an open-vocabulary model or manual labels.
* COCO models often call Indian SUVs "truck"; these cases are routed to review.
* Only one plate per image is annotated in NP_1, so plates of background vehicles are
  unlabelled (missing positives for the plate class).

## Stage 2: detector training (car + plate)

Two detectors are trained on the same data, split and evaluation:

| Model | Why |
|---|---|
| **RF-DETR-S** (main) | Real-time DETR (DINOv2 backbone), NMS-free one-to-one predictions, Apache-2.0 licence |
| **YOLO11s** (baseline) | Mature CNN detector, fast to train; AGPL-3.0 licence |

Environment (RF-DETR needs Python >= 3.10 and torch >= 2.2; kept separate from the 3.9 env):

```bash
py -3.12 -m venv C:/Users/<you>/venvs/anpr312
<venv>/Scripts/python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
<venv>/Scripts/python -m pip install -e ".[dev,train]"
```

Pipeline:

```bash
python scripts/export_coco.py                      # np1_car_clean -> np1_car_coco (COCO layout)
python scripts/train_yolo.py --model yolo11s.pt    # runs/yolo/yolo11s/
python scripts/train_rfdetr.py --epochs 50         # runs/rfdetr/small/
python scripts/evaluate_detectors.py --yolo runs/yolo/yolo11s/weights/best.pt     --rfdetr runs/rfdetr/small/checkpoint_best_total.pth   # reports/model_eval/
```

Both models are scored by one script against the same COCO test ground truth (pycocotools AP,
precision/recall/F1 at a fixed confidence, plate image recall, latency).

### Video inference

```bash
python scripts/infer_video.py --video path/to/traffic.mp4 \
    --yolo runs/yolo/yolo11s/weights/best.pt --rfdetr runs/rfdetr/small/checkpoint_best_total.pth
```

Writes `results/<video>/<video>_<model>.mp4` (car = blue, plate = amber), sample JPG frames and
`summary.md` (latency, detections per frame). Options: `--conf`, `--stride`, `--max-frames`,
`--max-width` (output is capped at 1920 px wide by default to save disk).

**Two-stage mode (`--two-stage`)** for wide traffic scenes. The training images are close-ups
(one car fills ~2/3 of the frame), so on a wide 4K scene the single models see plates of
~40 px and fail. In two-stage mode the fine-tuned model first finds the cars in the whole
frame (`--vehicle-source self`, default; or a COCO-pretrained YOLO11s with
`--vehicle-source coco`), each car is cropped from the **full-resolution** frame (10% padding),
and the same fine-tuned model finds the plate in each crop, a view that matches its training
data. Only vehicles at
least 300 px wide are searched (smaller plates are unreadable); plates are kept only if their
centre lies inside the vehicle box, and duplicates from overlapping crops are merged.

```bash
python scripts/infer_video.py --video path/to/traffic.mp4 --two-stage --stride 2 \
    --yolo runs/yolo/yolo11s/weights/best.pt --rfdetr runs/rfdetr/small/checkpoint_best_total.pth
```

### TensorRT FP16 deployment (main pipeline: RF-DETR-S used twice)

```bash
pip install "rfdetr[tensorrt]" "tensorrt-cu12<11"   # CUDA-12 drivers; default wheel is CUDA 13
python scripts/export_trt.py                          # -> weights/export/rfdetr_small_fp16/*.trt
python scripts/evaluate_detectors.py --pre-resize --out reports/model_eval_trt_preresize \
    --rfdetr runs/rfdetr/small/checkpoint_best_total.pth weights/export/rfdetr_small_fp16/rfdetr-small_fp16.trt
python scripts/infer_video.py --video path/to/traffic.mp4 --two-stage --vehicle-source self \
    --stride 2 --rfdetr weights/export/rfdetr_small_fp16/rfdetr-small_fp16.trt
```

The engine has a dynamic batch (1-8): batch 1 for the whole frame, a batch of car crops for the
plates. Engines are tied to the GPU and TensorRT version, so rebuild them on the target machine.
RF-DETR's own resize is slow for 4K frames and large crops, so the video script resizes to
512 x 512 with OpenCV first (same bilinear squash the model does; `--no-pre-resize` disables it).

| Test split (215 images) / video (1,800 frames) | PyTorch FP32 | TensorRT FP16 |
|---|---|---|
| AP50-95 / plate AP50-95 / car AP50-95 | 0.929 / 0.865 / 0.994 | 0.928 / 0.862 / 0.994 |
| Plate image recall @0.5 | 0.991 | 0.991 |
| Latency per test image | 77 ms | 18 ms |
| Two-pass video: ms per 4K frame / plates per frame | 293 / 1.95 | 70 / 1.95 |
| Weights size | 127 MB | 65 MB |

### Optimised GPU video pipeline (`scripts/run_pipeline.py`)

```bash
pip install PyNvVideoCodec        # NVDEC decode + NVENC encode
python scripts/run_pipeline.py --video path/to/traffic.mp4 --lanes 2
```

```
decode thread              lane threads x2 (own CUDA stream + TensorRT contexts)      encoder PROCESS
NVDEC -> RGB on GPU   -->  stage-1 graph: fp16 frame, resize, normalise, TRT b=1  --> draw boxes in place
(frame ring, events)       host: pick cars, crop boxes (even px)                     upload (pinned shm)
                           stage-2 graph: roi_align ALL crops, TRT b=N (1 batch)     NVENC h264 -> MP4
                           display graph: 2x2 area downscale -> pinned shared mem    per-frame JSONL
```

Every design choice was driven by a measurement on the RTX 2050 laptop:

| Problem measured | Fix |
|---|---|
| CPU AV1 decode + BGR conversion: 40 ms per 4K frame | **NVDEC** decodes into GPU memory with fused RGB output: 3 ms; frames never visit the CPU |
| Windows/WDDM: a TensorRT enqueue *blocks* the CPU for the whole inference (13.5 ms), so streams can't overlap | **CUDA graphs**: one context per batch size (TensorRT forbids shape changes between replays); launch 0.06 ms, and GPU time also drops (batch 1: 15.1 → 9.8 ms) |
| Dozens of small preprocessing kernels: 1.2 ms of GPU work took 6–16 ms of wall time (launch latency) | Each stage **fused into a single graph**; all car crops cut by one `roi_align` kernel (same sampling positions as the per-crop resize) |
| `torch.tensor(mean, device=cuda)` per call = hidden synchronous copy | Normalisation constants cached per device; one fused multiply-add |
| CPU throttled to ~33% of base performance while the GPU runs (shared laptop power budget): CPU MPEG-4 encode 8 → 77–350 ms/frame | **NVENC** hardware encoder in a **separate process** (own GIL), fed through shared memory registered as **pinned** memory: GPU → shared memory directly |
| Spinning `cudaStreamSynchronize` wastes CPU power the GPU needs | Blocking CUDA events (threads sleep while waiting) |

Parity with the eager reference on 100 frames: 414/414 cars and 278/278 plates matched (mean IoU
0.976, mean score difference 0.004).

**Full video (3,600 4K frames, both runs write an annotated 1080p video):**

| | Sequential (TensorRT, CPU decode/encode) | Optimised pipeline |
|---|---|---|
| End-to-end throughput | 7.4 FPS | **19.6 FPS (2.7x)** |
| GPU utilisation | – | 98% |
| Cars / plates per frame, frames with a plate | 3.95 / 1.95 / 94.7% | 3.94 / 1.96 / 95.1% |

At 98% GPU utilisation the pipeline is now bound by GPU compute (~51 ms per frame, ~70% of it
the stage-2 plate pass over ~3.5 car crops). Further speed needs less GPU work per frame, e.g.
vehicle tracking with plate re-detection every N frames, or an INT8 engine.

