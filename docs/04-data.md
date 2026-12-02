# 04 · Data

Bosch brief: **1. open-source dataset** and **4a. data analysis**.

This guide covers both datasets: the detection dataset (cars + plates) and the OCR dataset
(plate crops + text). Source numbers: `data/processed/np1/summary.json`,
`np1_car/subset_summary.json`, `np1_car_clean/clean_summary.json`,
`reports/data_analysis_car_clean/`, `data/processed/ocr/ocr_dataset_summary.json`.

## Part A: detection dataset

### 1. Dataset search and choice

The first search looked for one open dataset with cars, trucks, buses, two-wheelers and
three-wheelers, each with a plate box **and** plate text, under a clear licence. None exists.

| Candidate | What it labels | Why not chosen |
|---|---|---|
| Traffic vehicles Object Detection (Kaggle) | Indian roads; vehicle and plate boxes | No plate text, so no OCR ground truth; licence unverified |
| DataCluster Indian Number Plates | Plate boxes and text | Conflicting licences (CC0 vs CC BY-NC-ND on the mirror) |
| witvix Indian truck plates | 470 truck images, plate text | Trucks only (kept as a possible extra OCR test set) |
| CCPD, UFPR-ALPR, AOLP, UC3M-LP | Plate boxes and text | Chinese, Brazilian, Taiwanese, Spanish plates; UFPR on request only |
| Indian-LPR, IDD | Indian plates; Indian scenes | Indian-LPR images not public; IDD has no plate labels |

**NP_1 was chosen** ([ADR-0001](adr/0001-np1-with-auto-labelled-vehicles.md)). It is Indian,
every annotation carries a human-typed plate transcription, and it mixes three capture
conditions. Its gap, the missing vehicle boxes, can be filled automatically. Missing plate text
could not be filled without putting OCR errors into the ground truth.

| Source folder | Content | XML | Images |
|---|---|---:|---:|
| `State-wise_OLX` | Used-car listing photos, by state code; tiny (median 272 px wide) | 603 | 602 |
| `google_images` | Mixed web images; a few bikes, autos, plate-only shots | 440 | 442 |
| `video_images` | Street-video frames; the same car repeats (up to 41 frames) | 654 | 654 |

Format: Pascal VOC, one `<object>` per plate, with the object name being the plate text. One
XML has no image, which leaves **1,696 annotated images**.

> **Open item:** the public source URL and licence of NP_1 must be added here and in
> [10](10-code-quality-and-testing.md#6-licences).

### 2. Vehicle auto-labelling

`scripts/autolabel_vehicles.py` → `anpr.data.autolabel_pipeline.run_autolabel`

1. **Two COCO-pretrained detectors** run on every image at 640 px, confidence ≥ 0.20, keeping
   only car, motorcycle, bus and truck (mapped to project classes in `anpr.classes`):
   - **YOLO11x** (primary): strong COCO accuracy, tight boxes;
   - **RT-DETR-x** (second opinion): a transformer without NMS, whose errors correlate weakly
     with a CNN's.
2. **Class-agnostic Weighted Boxes Fusion** (`anpr.geometry.fuse_detections`):
   - detections are clustered greedily at IoU ≥ 0.55, with at most one box per model per cluster;
   - the fused box is the score-weighted mean of its cluster;
   - the fused score is the *sum of member scores ÷ number of models*, so a box seen by only one
     model scores at most 0.5;
   - the class is ignored while matching, so a car/truck disagreement becomes one flagged box,
     not two overlapping boxes.
3. **Plate owner** (`anpr.data.autolabel.select_plate_owner`): the vehicle box with the highest
   containment of the plate box (≥ 0.8). On a tie the smallest box wins, because it is the
   nearer object. IoU is the wrong measure here: a plate inside a car has a tiny IoU with it.
4. **Tiers** (`anpr.data.autolabel.decide_labels`, thresholds in `TierConfig`):

| Tier | Condition | Reason code |
|---|---|---|
| reject | No fused vehicle with score ≥ 0.25 | `no_vehicle_detected` |
| review | The plate is inside no vehicle | `plate_not_inside_vehicle` |
| review | Only one model found the owner | `owner_single_model` |
| review | Owner score < 0.5 | `owner_low_score` |
| review | The models disagree on the owner's class | `owner_class_disagreement` |
| review | A background vehicle seen by one model scores ≥ 0.3 | `unconfirmed_extra_vehicle` |
| review | The XML image size does not match the real image (rotation or aspect change) | `voc_size_mismatch` |
| accept | None of the above | - |

Raw detections are cached per model, so changing a threshold re-tiers all images in seconds.

**Result:** accept 1,275 (75.2%), review 410, reject 11. The review reasons were class
disagreement 237, low score 152, single model 98, unconfirmed extra vehicle 57, size
mismatch 4. Owner class: car 1,545, truck 102, two-wheeler 30, bus 8, none 11.

### 3. Human review: one decision per vehicle

`scripts/review_vehicles.py` → `anpr.data.review`

- The 421 flagged frames are grouped by plate number, so **one key press decides a whole
  vehicle**. The screen shows up to six of the vehicle's frames, and the suggested class is a
  score-weighted vote across them.
- Vehicles are shown **test first**, then val, then train, so the evaluation labels are
  verified first.
- An accepted class is written to **every** frame of the vehicle, so a car is never a truck in
  another frame.
- **Idempotent:** labels are rebuilt from a pristine backup (`labels_auto/`) before decisions
  are applied, so a decision can be changed and re-applied safely.

**Result:** 198 vehicle decisions covering 616 frames: car 118, truck 21, drop 59. Tiers after
review: accept 1,594, dropped 82, review 11, reject 9. The 20 frames left in review or reject
are two-wheelers, buses and plate-only images, which the car dataset does not use.

### 4. Car subset, cleaning and split

**Subset** (`scripts/make_car_subset.py` → `anpr.data.subset`). An image is included when its
plate's owner is a car. Labels are re-indexed to `car = 0`, `plate = 1`; images are
hard-linked. Result: 1,521 images. Excluded images: truck 50, two-wheeler 30, bus 4. Removed
other-class boxes: truck 142, two-wheeler 98, bus 26.

**Cleaning** (`scripts/clean_car_dataset.py --remove-inside` → `anpr.data.clean`). Auto-labelling
also boxed small background cars. Deleting only their labels would teach the detector that
visible cars are background. Instead:

- secondary cars smaller than ⅓ of the main car's area are **removed and painted grey**
  (114, the YOLO letterbox grey), except over the main car and the plate;
- with `--remove-inside`, small boxes inside the main car's box are also removed;
- duplicate boxes over one car (IoU ≥ 0.7, left behind by per-class NMS) are dropped without
  paint.

Result: 900 boxes removed and painted in 528 images, 66 duplicates dropped. Car boxes went from
2,510 to 1,544.

**Grouped split** (`scripts/make_splits.py` → `anpr.data.split.grouped_split`,
[ADR-0002](adr/0002-split-grouped-by-plate.md)):

- the group key is `plate:<text>` (the image id when the text is invalid);
- the split is 70 / 15 / 15, stratified by source folder, seed 42;
- groups are processed largest first, each assigned to the split furthest below its target.

| Split | Images | Cars | Plates | Distinct plates | OLX | Web | Video |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 1,096 | 1,114 | 1,096 | 541 | 387 | 276 | 433 |
| val | 210 | 212 | 210 | 140 | 82 | 50 | 78 |
| test | 215 | 218 | 215 | 148 | 82 | 53 | 80 |

**Leakage check:** 0 plate numbers in more than one split. The split is made once on the
master dataset and copied into every derived dataset. `scripts/export_coco.py` writes the same
split in RF-DETR's COCO layout. Annotation ids start at 1, because pycocotools treats id 0 as
unmatched.

### 5. Data analysis

`scripts/analyze_dataset.py` → `anpr.data.analysis`; full report in
`reports/data_analysis_car_clean/data_analysis.md` (tables and figures).

| Finding | Value | Consequence |
|---|---|---|
| Car box size | 100% COCO-large; median area 67% of the image | No small cars in training: two-stage inference on video (ADR-0004); scale augmentation |
| Plate width at 640 px input | median 146 px; 0.8% COCO-small | On a whole 4K frame a plate shrinks to about 40 px, far outside training |
| Plate width at native resolution | median 119 px; **25.9% under 80 px** | Small plates are expected to fail OCR; results reported by plate width |
| Repeats | 829 valid distinct plates, 1.76 images each, up to 41 | Grouped split; review per vehicle |
| Text validity | 95.9% match an Indian format; 36 state codes (Maharashtra 181 plates) | Invalid labels kept for detection, corrected or excluded for OCR |
| Box positions | Plates in the lower middle; cars cover almost the whole frame | Close-up bias, unlike a traffic camera |

Two transcription errors found later, during OCR error analysis, were confirmed on the images
and are corrected in `data/review/label_corrections.csv`: `MH4705851` → `MH47Q5851` and
`MHD1CV9311` → `MH01CV9311`.

### 6. Limitations of the detection data

- Vehicle boxes are machine labels. A sample of 100 accepted overlays is saved in
  `np1/review/accept_sample/` for an audit, which has not been counted yet.
- NP_1 labels one plate per image. Plates on large background cars are unlabelled.
- Every image is a close-up, so there are no wide traffic scenes.
- Cars only; trucks, buses and two-wheelers are labelled but not trained. COCO has no
  auto-rickshaw class.

## Part B: OCR dataset

### 7. OCR dataset

`scripts/build_plate_crops.py` → `anpr.recognition.crops`;
`scripts/apply_ocr_review.py` → `anpr.recognition.dataset`

| Source | Content | Text labels | Crops |
|---|---|---|---:|
| NP_1 (Indian) | Every readable plate of the master dataset, cut from the original image | Human (VOC name) | 1,683 |
| CarLongPlate (Vietnamese) | `CarLongPlate*` images of a public Roboflow plate archive: parking-gate camera, 1,000 originals + 3,904 zoomed/cropped copies | None (boxes only), created in §8 | 4,904 |

Not used: the archive's motorbike (two-row) images, kept for the two-wheeler stage, and its
worldwide, military and pre-augmented images, which have noisy text around the plates and add
little new information.

**Crops.** Each plate is stored once as a *context crop*: the box plus 25% margin. Training
cuts a jittered box inside that margin to imitate imperfect detector boxes. Evaluation always
cuts the tight box plus 5%, which is also what the video pipeline uses.

**Splits** ([ADR-0002](adr/0002-split-grouped-by-plate.md)):

- NP_1 keeps the detector's split, so no plate crosses between detection test and OCR train.
- CarLongPlate is split 70/15/15 by **unique plate**. A first split balanced crop counts, but
  cars photographed up to 109 times left train with only 71 distinct plates.

| Source | Train crops (plates) | Val crops (plates) | Test crops (plates) |
|---|---|---|---|
| NP_1 | 1,170 (615) | 240 (175) | 273 (183) |
| CarLongPlate | 2,661 (104) | 448 (22) | 449 (22) |

**Label audit.** A drop in validation accuracy was traced to one car labelled three ways
(`51F59011`, `51F59017`, `51F5901`) across train and val. Since then, every pair of plate
strings one edit apart is listed (`near_duplicate_texts`) and checked on the crops. Fixes go
into `data/review/label_corrections.csv`, one row per fix with a reason, and are applied
**before** splitting. Result:

- 55 crops corrected or dropped;
- 6 NP_1 texts moved wholly to test;
- 0 texts in both test and train/val;
- 49 labels that break their region's format are kept, because real plates of that kind exist.

**Character balance (training labels):** digits dominate. The letter `O` appears **17** times
against **2,866** zeros, and `W` **55** times against **656** `M`s. This imbalance explains
5 of the 6 wrong plates on the UK video ([09](09-evaluation.md#3-end-to-end-unseen-video)).

| Crop geometry | NP_1 | CarLongPlate |
|---|---:|---:|
| Median plate width × height (px) | 122 × 37 | 102 × 31 |
| Tall crops (height/width > 0.5: two-row or tilted) | 6.7% | 4.8% |

### 8. OCR ground truth for CarLongPlate

`scripts/pseudo_label_plates.py` → `anpr.recognition.pseudo_label`;
`scripts/make_ocr_review.py`; [ADR-0006](adr/0006-pseudo-labels-with-confirmation-and-review.md)

OCR proposes, evidence confirms, a person decides:

1. PaddleOCR's English recogniser (PP-OCRv4) reads the evaluation crop.
2. The reading must fit the Vietnamese format `NN L[L] [N]NNNN[N]`, after position-wise
   correction of systematic confusions (a letter slot holding `6` becomes `G`, `4` becomes
   `A`, …).
3. **Confirmation:** a string is accepted only if it is read confidently (≥ 0.9) and without
   correction on at least 2 other views of the same car, or if a second engine agrees. A random
   error rarely produces the same 8–9 character string on several images. EasyOCR was dropped
   as the second engine: on this font it reads the leading `5` as `6`, and it agreed with
   PaddleOCR on 0 of 40 crops in a trial.

**Proposals:** 3,184 accepted (median confirmation from 26 views) and 1,720 sent to review.
Review reasons: invalid format 1,042, valid only after correction 348, low confidence 259,
no reading 51, a single view only 20.

**Review page** (`data/processed/ocr/review.html`, keyboard-driven) has three tabs:

- *groups to check*: one card per proposed string;
- *auto-accepted*: groups confirmed automatically, to scan;
- *hard crops*: crops with no plausible reading, to type, mark unreadable or skip.

**Decisions:** 3,560 confirmed or typed, 1,093 skipped, 251 unreadable.

**Test-set rule:** only `human` (NP_1) and `reviewed` labels may enter test. In the final
dataset every CarLongPlate label is reviewed (3,558 crops). PaddleOCR keeps a head start on
CarLongPlate test, because the labels began as its readings; [09](09-evaluation.md) marks this.
