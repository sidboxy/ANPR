# Detector comparison (test split)

Test split: `data\processed\np1_car_coco\test` (215 images, 433 boxes). Precision/recall/F1 at confidence 0.5, IoU 0.5. Latency: batch 1, this machine, pre/post-processing included. COCO size APs are -1 where the test set has no objects of that size.

| model | AP50-95 | AP50 | AP75 | plate AP50-95 | car AP50-95 | plate image recall @0.5 | latency ms (mean) | latency ms (p95) |
|---|---|---|---|---|---|---|---|---|
| YOLO (yolo11s) | 0.914 | 0.990 | 0.985 | 0.852 | 0.976 | 0.986 | 62.664 | 164.187 |
| RF-DETR-S (small) | 0.929 | 0.999 | 0.994 | 0.865 | 0.994 | 0.991 | 78.540 | 111.407 |

## Per class

| model | class | AP50-95 | AP50 | AP_small | AP_medium | AP_large | precision | recall | f1 | tp | fp | fn |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| YOLO (yolo11s) | car | 0.976 | 0.990 | -1 | -1 | 0.976 | 0.995 | 0.991 | 0.993 | 216 | 1 | 2 |
| YOLO (yolo11s) | plate | 0.852 | 0.990 | 0.873 | 0.843 | 0.874 | 0.995 | 0.986 | 0.991 | 212 | 1 | 3 |
| RF-DETR-S (small) | car | 0.994 | 0.998 | -1 | -1 | 0.994 | 0.995 | 0.991 | 0.993 | 216 | 1 | 2 |
| RF-DETR-S (small) | plate | 0.865 | 1 | 0.873 | 0.856 | 0.888 | 1 | 0.991 | 0.995 | 213 | 0 | 2 |
