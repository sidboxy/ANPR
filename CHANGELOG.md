# Changelog

All notable changes to this project. Format based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.1.0] - 2026-11-29

### 27 Nov: detection data
- NP_1 chosen as the dataset; VOC parsing and image pairing (`anpr.data.voc`).
- Vehicle auto-labelling with YOLO11x + RT-DETR-x, class-agnostic WBF, plate ownership by
  containment, accept/review/reject tiers (`autolabel_vehicles.py`).
- Grouped, stratified, leakage-free split by plate text (`make_splits.py`).
- Data analysis report (`analyze_dataset.py`).

### 28 Nov: review, cleaning, detectors
- Per-vehicle review tool with idempotent application (`review_vehicles.py`).
- Car-only subset (`make_car_subset.py`); removal and painting of small background cars, and
  duplicate removal (`clean_car_dataset.py`); dataset viewer (`view_dataset.py`).
- COCO export; RF-DETR-S and YOLO11s fine-tuning; shared detector evaluation.
- Video inference; whole-frame failure found (5.1% of frames with a plate).
- Two-stage inference with the same fine-tuned model (94.8% of frames with a plate).
- TensorRT FP16 export (about 4× faster, same accuracy); OpenCV pre-resize for 4K input.

### 29 Nov: GPU pipeline, OCR, tracking, evaluation, documentation
- GPU pipeline: NVDEC, two lanes with CUDA graphs, fused crop kernel, NVENC encoder process
  with pinned shared memory (7.4 → 19.6 FPS).
- OCR dataset from NP_1 + CarLongPlate; PaddleOCR pseudo-labels with multi-view confirmation;
  review page; near-duplicate label audit with `label_corrections.csv`.
- OCR baselines (EasyOCR, PaddleOCR), CRNN from scratch, SVTRv2-T zero-shot and fine-tuned;
  TensorRT export of the recogniser.
- OCR inside the pipeline (third CUDA graph); IoU tracker, per-car voting, GB plate-format
  rules.
- Video benchmark with blind, reusable ground truth (`make_video_review.py`,
  `evaluate_video.py`): 80.7% of readable vehicles read exactly right.
- Documentation: HTML design report (`build_report.py`), Markdown guides, ADRs, and a generated
  API and CLI reference (`build_api_docs.py`); help texts on every CLI option.

### Fixed
- `roi_align` computed crop coordinates in fp16 on fp16 frames (up to 2 px error on the right
  half of 4K frames). Replaced by `gpu_ops.bilinear_crops`, which uses fp32 coordinates.
- Two NP_1 transcription typos (`MH4705851` → `MH47Q5851`, `MHD1CV9311` → `MH01CV9311`) and
  seven CarLongPlate review misreads, found by error analysis and the near-duplicate audit.
- Duplicate car boxes left by per-class NMS after review (removed in cleaning).
