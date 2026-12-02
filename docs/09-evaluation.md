# 09 · Evaluation

Bosch brief: **3. test** and **4c. performance metrics**. There are three levels of
evaluation, each on data never used for training or model selection:

| Level | Data | Unit | Script |
|---|---|---|---|
| Detector | 215 test images, 433 boxes (NP_1 test split) | box / image | `scripts/evaluate_detectors.py` |
| OCR | 722 test crops: 273 NP_1 + 449 CarLongPlate, all labels human-checked | plate crop | `scripts/evaluate_ocr.py` |
| End to end | 4K UK video, 3,600 frames, blind human ground truth | vehicle passage | `scripts/evaluate_video.py` |

## 1. Detector

Source: `reports/model_eval/`, `reports/model_eval_trt_preresize/`, `reports/model_eval_trt_direct/`.
Implementation: `anpr.evaluation.metrics`.

| Metric | Definition | Why |
|---|---|---|
| AP50-95 | COCO AP over IoU 0.50:0.05:0.95 (pycocotools) | Rewards tight boxes, which the OCR crop needs |
| AP50 / AP75 | AP at one IoU threshold | Found at all / tightly boxed |
| AP small / medium / large | AP by COCO area | Scale behaviour (every test car is "large") |
| Precision, recall, F1 @ conf 0.5 | Greedy one-to-one matching at IoU 0.5 | The deployment operating point |
| Plate image recall | Share of images where *every* plate is found | Share of vehicles whose plate reaches OCR |
| Latency mean / p95 | Batch 1 on the RTX 2050, pre/post-processing included | Real-time budget, stalls |

| Model | AP50-95 | AP50 | AP75 | Plate AP | Car AP | Plate image recall | ms mean | ms p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO11s (PyTorch) | 0.914 | 0.990 | 0.985 | 0.852 | 0.976 | 98.6% | 62.7 | 164.2 |
| RF-DETR-S (PyTorch) | **0.929** | **0.999** | **0.994** | **0.865** | **0.994** | **99.1%** | 78.5 | 111.4 |
| RF-DETR-S TensorRT FP16 (deployed) | 0.928 | 0.999 | 0.989 | 0.862 | 0.994 | 99.1% | **18.2** | **26.8** |
| RF-DETR-S TensorRT FP16, GPU preprocessing (pipeline runtime) | 0.929 | 0.999 | 0.989 | 0.863 | 0.995 | 99.1% | 21.7 | 32.4 |

Per class at confidence 0.5 (PyTorch):

| Model | Class | Precision | Recall | F1 | TP | FP | FN |
|---|---|---:|---:|---:|---:|---:|---:|
| YOLO11s | car | 0.995 | 0.991 | 0.993 | 216 | 1 | 2 |
| YOLO11s | plate | 0.995 | 0.986 | 0.991 | 212 | 1 | 3 |
| RF-DETR-S | car | 0.995 | 0.991 | 0.993 | 216 | 1 | 2 |
| RF-DETR-S | plate | **1.000** | **0.991** | **0.995** | 213 | 0 | 2 |

**Reading the results**

- RF-DETR-S wins on every accuracy metric. The gain is **box tightness** (AP75, car AP), not
  finding more objects. Both models make the same car errors.
- Plates are the hard class for both (thin, small: a few pixels of offset cost a lot of IoU).
- The TensorRT engine matches PyTorch within FP16 rounding (≤ 0.003 AP; same 213/215 plates)
  and is about 4× faster. The pipeline runtime's GPU preprocessing matches within 0.001.
- Scores are near the ceiling on 433 close-up boxes. **The test split does not predict video
  behaviour**: the ranking reversed on whole 4K frames ([05](05-detection-models.md#4-testing-on-real-traffic-whole-frame-detection-fails-on-plates)).

## 2. OCR

Source: `reports/ocr_eval/summary.md` and `*/metrics.json`. Implementation:
`anpr.recognition.metrics`, `anpr.recognition.evaluation`.

| Metric | Definition |
|---|---|
| Exact | Share of crops whose whole plate string is right |
| CER | Character error rate: Levenshtein edits ÷ ground-truth length |
| Raw / post-processed | Before / after `extract_plate` (format correction, removal of surrounding text): the deployed step |
| Plate-averaged | Exact match per distinct plate, averaged (CarLongPlate repeats cars) |
| Tall | Height/width > 0.5: two-row or tilted plates |

| Model | NP_1 exact | NP_1 CER | CarLong exact* | CarLong plate-avg | Tall | **All exact** | All raw | ms/crop | Device |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **SVTRv2-T fine-tuned (NP_1+CarLong), TensorRT FP16** | **79.5%** | **3.4%** | **99.3%** | **98.4%** | 68.9% | **91.8%** | 91.8% | **2.2** (0.83 @16) | GPU |
| SVTRv2-T fine-tuned (NP_1+CarLong) | 79.5% | 3.5% | 99.3% | 98.4% | 68.9% | 91.8% | 91.8% | 8.3 | GPU |
| SVTRv2-T fine-tuned (NP_1 only) | 76.9% | 4.0% | 96.2% | 96.6% | 66.7% | 88.9% | 87.4% | 7.2 | GPU |
| SVTRv2-T zero-shot | 46.2% | 13.6% | 96.0% | 92.7% | 57.8% | 77.1% | 74.2% | 7.6 | GPU |
| PaddleOCR det+rec | 48.0% | 18.2% | 93.3% | 93.3% | **73.3%** | 76.2% | 74.4% | 113.5 | CPU |
| PaddleOCR rec | 33.3% | 26.2% | 91.1% | 90.5% | 24.4% | 69.3% | 63.4% | 74.1 | CPU |
| CRNN from scratch | 18.3% | 21.6% | 87.1% | 79.1% | 48.9% | 61.1% | 61.1% | 5.1 | GPU |
| EasyOCR | 12.1% | 38.9% | 4.0% | 8.2% | 6.7% | 7.1% | 5.7% | 23.2 | GPU |

\* PaddleOCR has a head start on CarLongPlate: those labels began as its readings before
human review.

**Reading the results**

- **Fine-tuning SVTRv2-T is the winner.** On Indian plates it goes from 46% zero-shot (48% for
  PaddleOCR) to 79.5%, and cuts CER from 18% to 3.5%.
- **CarLongPlate helps without hurting NP_1:** Vietnamese 96.2% → 99.3%, NP_1 76.9% → 79.5%,
  which is within the noise of 273 crops.
- **Two-row plates are the weak spot.** PaddleOCR det+rec, which splits lines first, is best
  on tall crops.
- **Post-processing helps weak models most** (PaddleOCR rec 63.4% → 69.3%); the fine-tuned
  model's raw output is already clean.
- **Label corrections changed the numbers.** Two NP_1 typos were found in error analysis and
  fixed in `label_corrections.csv`. Before the fix, the fine-tuned model scored 76.2% on NP_1
  and the NP_1-only model 78.8%, so the conclusion about the extra data only became clear
  once the labels were correct.
- Remaining NP_1 errors: two-row plates read out of order, 0/D/O and Q/0 confusions, heavy
  blur or tiny crops, occlusion. Galleries: `reports/ocr_eval/*/failures_*.jpg`.

## 3. End to end: unseen video

Source: `reports/video_eval/Traffic-Flow-In-SnapYT.App/<run>/`. Implementation:
`anpr.evaluation.video_benchmark` ([ADR-0010](adr/0010-per-vehicle-video-benchmark.md)).

### Benchmark design

- **Unit: the vehicle passage** (the standard ANPR read rate). Frame-level counting would let
  a car seen for 300 frames count 300 times.
- **Blind ground truth** (`scripts/make_video_review.py`): one card per tracked car, with plate
  crops at full 4K resolution from several frames. The reviewer types the plate *before* seeing
  the model's reading.
- **Vehicle status:** `plate` (readable, scored), `partial`, `unreadable`, `no_vehicle`.
  Reports on non-scored vehicles count against precision.
- **Reusable:** ground truth is stored per vehicle together with its car box in every frame. A
  new run (other tracker, ROI, model) is mapped to the same vehicles by box overlap.

Ground truth: 61 tracked vehicles. 31 have a readable plate, 24 are unreadable, 5 partial, and
1 is a false detection.

### Metrics

| Metric | Definition |
|---|---|
| Accuracy | Readable vehicles with the exact correct plate reported ÷ readable vehicles |
| Capture | Readable vehicles with ≥ 1 plate reading |
| Precision | Correct reports ÷ all reports (wrong text, duplicates and reports on partial or unreadable cars are errors) |
| CER | Of each readable vehicle's main report |
| Method comparison | Same vehicles scored by one random frame, the most confident frame, and the vote |
| Accuracy by plate width | Single-read accuracy by plate width in the 4K frame |
| Tracking | Tracks per vehicle (fragmentation), tracks covering two vehicles (switches) |

### Results

| Variant | Accuracy | Precision | Reports | Mean CER | Random frame | Most confident frame | Vote |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Vote + GB format rules (pipeline)** | **80.7%** | 61.0% | 41 | 5.5% | 61.3% | 74.2% | 80.7% |
| Vote, no format rules | 51.6% | 38.1% | 42 | 12.4% | 38.7% | 51.6% | 51.6% |
| Vote + GB rules, report valid formats only | 80.7% | **75.8%** | 33 | 5.5% | 61.3% | 74.2% | 80.7% |

Capture is 100%: every readable car was read at least once.

| Plate width (4K px) | Single reads | Exact |
|---|---:|---:|
| < 80 | 66 | 0.0% |
| 80–120 | 344 | 8.4% |
| 120–160 | 1,523 | 56.3% |
| 160–200 | 3,169 | 77.1% |
| > 200 | 1,134 | 73.8% |

Tracking: 1.13 tracks per readable vehicle (4 cars split in two), 0 identity switches.

### Every error

| Vehicle | Truth | Reported | Reads | Single reads exact | Cause |
|---|---|---|---:|---:|---|
| v009 | `WR02FKD` | `WR02FKO` | 146 | 2.7% | D read as 0, then GB rule 0→O |
| v019 | `DU62HYJ` | `OU62HYJ` | 321 | 13.7% | D read as 0, then 0→O |
| v020 | `EF10DZT` | `EF10OZT` | 218 | 20.6% | D read as 0, then 0→O |
| v052 | `OU06XRO` | `DU06XRO` | 41 | 4.9% | O read as D (the reverse confusion) |
| v053 | `CE61WYL` | `CE61MYL` | 425 | 0.2% | W read as M on 424 of 425 frames |
| v026 | `KBY` | `A47KBY` | 37 | 54.0% | Only 3 letters ever visible: likely a partial-plate label |

Five of six errors trace to the training labels' character balance: `O` appears 17 times vs
2,866 zeros, `W` 55 vs 656 `M`s ([04](04-data.md#7-ocr-dataset)). Most of the 16 false reports
are partial plates at the frame edge or plates of cars marked unreadable, and most of them fail
the UK format. That is why reporting only valid formats raises precision to 75.8% at no cost.

### What this result claims, and what it does not

- **Small sample:** with 31 readable vehicles, the 95% Wilson interval around 80.7% is about
  64–91%. One video, one camera, daylight.
- **It measures reading, not detection:** only cars tracked for ≥ 5 frames got a card. Cars
  never detected are not counted.
- **Labels as given:** three cards look like labelling slips (#31 should be partial; #61 is the
  same car as #63; #6's plate is visible in 3 crops). With them fixed, accuracy would be 83.3%
  (25/30). The headline keeps 80.7%.
- **Mild test-set tuning:** the GB rules were written after seeing early readings of this video
  ([08](08-tracking-and-voting.md#4-plate-format-rules)).

### Fixes ranked by value

1. Report only valid-format plates: precision 61% → 76%, no accuracy loss.
2. Ignore plates narrower than about 120 px when voting: this removes 410 readings that are
   0–8% accurate.
3. Constrained CTC decoding: at a letter position, take the most likely *letter* from the
   scores instead of remapping a `0`. The image then decides between D and O, with no
   retraining.
4. Credit each plate to the car crop it was detected in, instead of box overlap.
5. UK training data (synthetic UK-font plates or a public set, never this video).

## 4. Reproduce

```bash
python scripts/evaluate_detectors.py --yolo runs/yolo/yolo11s/weights/best.pt --rfdetr runs/rfdetr/small/checkpoint_best_total.pth
python scripts/evaluate_ocr.py --engine trt --trt-engine weights/export/ocr_svtrv2_t_fp16/svtrv2_t_fp16.trt
python scripts/evaluate_video.py --run results/Traffic-Flow-In-SnapYT.App/Traffic-Flow-In-SnapYT.App_pipeline_nvdec_2lane_graphs_ocr.jsonl
```
