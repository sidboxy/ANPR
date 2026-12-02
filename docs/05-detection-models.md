# 05 · Detection models

Bosch brief: **2. models**, **3. train and test**, **4b. model architecture**. Metrics are in
[09](09-evaluation.md#1-detector).

## 1. Candidates and choice

| Model | Role | Why | Licence |
|---|---|---|---|
| **RF-DETR-S** | Main detector | Real-time DETR. Its DINOv2 backbone was pretrained without labels on about 142 M images, which suits a 1.1 k-image fine-tune. One-to-one (Hungarian) matching gives one box per object with no NMS, so none of the duplicate car/truck boxes seen in labelling. Fits 4 GB with gradient checkpointing | Apache-2.0 |
| **YOLO11s** | Baseline | Industry-standard CNN: multi-scale heads (strides 8/16/32), mosaic and scale augmentation, fast. A transformer against a CNN on one split is a fair architecture comparison | AGPL-3.0 |
| YOLO11n | Not trained | Accuracy, not speed, was the limit at this data size; speed was solved with TensorRT | AGPL-3.0 |
| Larger RF-DETR, RT-DETR-x | Not trained | Too large to fine-tune comfortably in 4 GB; RT-DETR-x is used only for labelling | Apache-2.0 |

The deployed path uses only Apache-2.0 components. Ultralytics is limited to the baseline and
offline labelling ([ADR-0003](adr/0003-rfdetr-s-main-detector.md)).

## 2. Architectures

| | RF-DETR-S | YOLO11s |
|---|---|---|
| Input | 512 × 512 (multi-scale 416–640 in training) | 640 × 640 |
| Backbone | DINOv2 ViT-S, 16 px patches, windowed attention | CNN (C3k2 blocks, SPPF, C2PSA) |
| Neck / features | One projected feature map, **stride 16** (`P4`) | PAN neck, three heads at **strides 8, 16, 32** |
| Head | 3-layer deformable decoder, 300 queries, two-stage query selection | Dense per-cell box and class predictions |
| Assignment | Hungarian one-to-one matching | Task-aligned many-to-one assignment |
| Post-processing | None (top-k scores) | NMS |

Source of the RF-DETR settings: `runs/rfdetr/small/training_config.json`. The model config
there gives `encoder: dinov2_windowed_small`, `resolution: 512`, `patch_size: 16`,
`projector_scale: [P4]`, `dec_layers: 3`, `num_queries: 300`, `group_detr: 13`.

**Why it matters:** with a single stride-16 map, a plate that is 9 px tall at the model input is
smaller than one patch. YOLO's stride-8 head gives the same plate several cells. This, plus
the training scale range, explains the whole-frame results in §4.

## 3. Training

Both models start from public COCO weights and see the same 1,096 train and 210 val images
(RF-DETR in COCO layout, YOLO in YOLO layout, same split). Training ran in the py3.12
environment.

| Setting | RF-DETR-S (`scripts/train_rfdetr.py`) | YOLO11s (`scripts/train_yolo.py`) | Why |
|---|---|---|---|
| Batch | 4 × gradient accumulation 4 = 16 | 8, AMP | 4 GB GPU; 16 is the reference recipe (RF-DETR used 1.4 GB at batch 2) |
| Optimiser | AdamW, lr 1e-4, backbone lr 1.5e-4, layer decay 0.8, weight decay 1e-4, EMA 0.993 | Ultralytics defaults | Library fine-tuning defaults |
| Scale augmentation | multi-scale ≈ 0.8–1.25×; *expanded scales off* | `scale=0.5` (0.5–1.5×) + mosaic; mosaic off for the last 10 epochs | Every training car is large, so scale augmentation is the only source of small objects. Expanded scales caused out-of-memory spikes on 4 GB |
| Memory | gradient checkpointing; best and last checkpoints only | - | 4 GB VRAM, little disk |
| Stopping | max 50 epochs, early stop after 10 without a 0.001 gain → **19 epochs** | 100 epochs, patience 25 → **all 100** (3.6 h) | |
| Best validation mAP50-95 | **0.911** at epoch 14 (starts at 0.900 after epoch 1) | **0.905** at epoch 97 (starts at 0.659) | Framework validators; test comparison in [09](09-evaluation.md) |
| Seed | 42 | 42 | |

RF-DETR's pretrained backbone separates objects from the first epoch. YOLO needs most of its
100 epochs to catch up. Curves: `runs/rfdetr/small/metrics.csv`,
`runs/yolo/yolo11s/results.csv` (also plotted in the [HTML report](report/index.html#m2-train)).

## 4. Testing on real traffic: whole-frame detection fails on plates

The test split contains only close-ups. Both models were therefore run on a 4K UK motorway
video (3,600 frames at 60 FPS), resized as a whole frame to their input size
(`scripts/infer_video.py`).

| Design | Cars / frame | Plates / frame | Frames with a plate | ms / frame (PyTorch) |
|---|---:|---:|---:|---:|
| YOLO11s, whole frame | 1.76 | 0.62 | 50.9% | 32 |
| RF-DETR-S, whole frame | 3.96 | 0.05 | **5.1%** | 58 |

Source: `results/Traffic-Flow-In-SnapYT.App/summary.json`.

| Cause | RF-DETR-S | YOLO11s |
|---|---|---|
| Scale seen in training | Smallest training plate is about 115 px at input; the video plate, about 40 px, is far outside | Scale + mosaic reach about 35–40 px; the video plate (about 50 px at 640) is inside |
| Feature resolution | Stride 16: the plate is under one patch tall | Stride 8: several cells |
| Car boxes | One-to-one matching keeps one box per car | The dense head learned "a lot of car texture = one big box", and boxes whole groups of cars |

These explanations follow from the configurations and the observed outputs. An ablation (plate
recall on test images shrunk to 1.0/0.5/0.33/0.25×) would confirm the first one; it is listed in
[11](11-limitations-and-roadmap.md).

## 5. The fix: two-stage inference with one model

`anpr.inference.two_stage` ([ADR-0004](adr/0004-two-stage-same-model-inference.md))

1. **Stage 1:** the fine-tuned RF-DETR-S on the whole frame; keep its **car** boxes
   (confidence ≥ 0.4).
2. Cars narrower than 300 px (source pixels) are drawn but not searched: their plate would be
   under about 60 px and unreadable.
3. Each searchable car is cut from the **full-resolution** frame with 10% padding per side,
   which matches the training view of one car filling most of the image.
4. **Stage 2:** the *same* model runs on all crops in one batch; keep its **plate** boxes
   (≥ 0.4).
5. A plate is kept only if its centre lies inside its own (unpadded) car box. One plate per car;
   duplicates from overlapping crops are merged at IoU ≥ 0.5.

```python
# src/anpr/inference/two_stage.py · plates_for_vehicle
for p in crop_predictions:                         # stage-2 output, crop coordinates
    if p.class_id != plate_class_id or p.score < conf:
        continue
    box = (p.box[0] + x0, p.box[1] + y0, p.box[2] + x0, p.box[3] + y0)  # back to the frame
    if center_inside(box, vehicle_box):            # ignore a neighbour's plate in the padding
        plates.append(Prediction(PLATE_ID, p.score, box))
plates.sort(key=lambda p: p.score, reverse=True)
return plates[:max_plates]
```

| Design (two-stage runs: every 2nd frame) | Stage 1 | Stage 2 | Cars / frame | Plates / frame | Frames with plate | ms / frame |
|---|---|---|---:|---:|---:|---:|
| COCO YOLO11s → fine-tuned YOLO11s | COCO YOLO11s | YOLO11s (ours) | 20.9 | 2.25 | 93.5% | 280 |
| COCO YOLO11s → RF-DETR-S | COCO YOLO11s | RF-DETR-S (ours) | 20.9 | 2.78 | 96.1% | 504 |
| **RF-DETR-S → RF-DETR-S (chosen)** | RF-DETR-S (ours) | RF-DETR-S (ours) | 3.9 | **1.95** | **94.8%** | **293** |

Plates per frame rose from 0.05 to 1.95, without retraining. The chosen design uses only our
own model. A COCO stage 1 finds about 40% more plates, because our model misses distant cars
and vans it never saw in training, but it costs a second model and 72% more time. It stays
available as `--vehicle-source coco`. The lasting fix is in the data: wider scale augmentation
and multi-car street images ([11](11-limitations-and-roadmap.md)).

## 6. Deployment: TensorRT FP16

`scripts/export_trt.py` builds an FP16 engine with dynamic batch 1–8: batch 1 for the frame,
batch N for the car crops. On the test split, AP moves by at most 0.003 and the same 213/215
plates are found. Latency drops from 79 ms to 18 ms per image, and the engine from 127 MB to 65 MB
([09](09-evaluation.md#1-detector)). The pipeline built around it is described in
[07](07-video-pipeline.md).

## 7. Code map

| File | Responsibility | Tests |
|---|---|---|
| [`scripts/train_rfdetr.py`](api/cli.md#train_rfdetr) | RF-DETR fine-tuning with 4 GB-safe defaults | training run |
| [`scripts/train_yolo.py`](api/cli.md#train_yolo) | YOLO baseline | training run |
| [`anpr.detection.trained`](api/anpr.detection.md#anprdetectiontrained) | One `predict(image, conf)` interface for YOLO, RF-DETR and engines | `test_video_inference` |
| [`anpr.inference.two_stage`](api/anpr.inference.md#anprinferencetwo_stage) | Car source, padded crops, plate filter, de-dup | `test_two_stage` (5) |
| [`anpr.inference.video`](api/anpr.inference.md#anprinferencevideo) | Sequential reference loop, run statistics | `test_video_inference` (6) |
| [`scripts/infer_video.py`](api/cli.md#infer_video) | Whole-frame and two-stage video runs | - |
| [`scripts/export_trt.py`](api/cli.md#export_trt) | Checkpoint → ONNX → TensorRT FP16 | - |
