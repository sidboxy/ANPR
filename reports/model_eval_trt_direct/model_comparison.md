# Detector comparison (test split)

Test split: `data\processed\np1_car_coco\test` (215 images, 433 boxes). Precision/recall/F1 at confidence 0.5, IoU 0.5. Latency: batch 1, this machine, pre/post-processing included. COCO size APs are -1 where the test set has no objects of that size.

| model | AP50-95 | AP50 | AP75 | plate AP50-95 | car AP50-95 | plate image recall @0.5 | latency ms (mean) | latency ms (p95) |
|---|---|---|---|---|---|---|---|---|
| RF-DETR-S TensorRT FP16 | 0.929 | 0.999 | 0.994 | 0.864 | 0.994 | 0.991 | 26.513 | 50.527 |
| RF-DETR-S TensorRT FP16 direct (GPU preprocessing) | 0.929 | 0.999 | 0.989 | 0.863 | 0.995 | 0.991 | 21.731 | 32.444 |

## Per class

| model | class | AP50-95 | AP50 | AP_small | AP_medium | AP_large | precision | recall | f1 | tp | fp | fn |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RF-DETR-S TensorRT FP16 | car | 0.994 | 0.999 | -1 | -1 | 0.994 | 0.995 | 0.991 | 0.993 | 216 | 1 | 2 |
| RF-DETR-S TensorRT FP16 | plate | 0.864 | 1 | 0.869 | 0.855 | 0.889 | 1 | 0.991 | 0.995 | 213 | 0 | 2 |
| RF-DETR-S TensorRT FP16 direct (GPU preprocessing) | car | 0.995 | 0.999 | -1 | -1 | 0.995 | 0.995 | 0.991 | 0.993 | 216 | 1 | 2 |
| RF-DETR-S TensorRT FP16 direct (GPU preprocessing) | plate | 0.863 | 1 | 0.864 | 0.855 | 0.888 | 1 | 0.991 | 0.995 | 213 | 0 | 2 |
