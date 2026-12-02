# Video inference

Video: `~\Downloads\Traffic-Flow-In-SnapYT.App.mp4` (3840x2160, 60 FPS). *Model ms*: detector call(s) per frame. *End-to-end FPS*: frames processed per wall-clock second including decode, drawing and encoding (blank for runs made before it was measured). *Plates read*: distinct plates after tracking cars and voting over every reading of a car (runs with OCR); *car tracks*: tracked cars.

| model | pipeline | frames | model ms (mean) | model ms (p95) | end-to-end FPS | GPU util | cars / frame | plates / frame | frames with plate | plates read | car tracks | output |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| YOLO (yolo11s) | sequential | 3600 | 32.29 | 38.11 |  |  | 1.758 | 0.615 | 50.9% |  |  | `Traffic-Flow-In-SnapYT.App_yolo11s.mp4` |
| RF-DETR-S (small) | sequential | 3600 | 57.75 | 68.45 |  |  | 3.959 | 0.051 | 5.1% |  |  | `Traffic-Flow-In-SnapYT.App_rfdetr_small.mp4` |
| yolo11s -> YOLO (yolo11s) | sequential | 1800 | 280.0 | 467.1 |  |  | 20.935 | 2.247 | 93.5% |  |  | `Traffic-Flow-In-SnapYT.App_2stage_yolo11s.mp4` |
| yolo11s -> RF-DETR-S (small) | sequential | 1800 | 504.37 | 709.44 |  |  | 20.935 | 2.781 | 96.1% |  |  | `Traffic-Flow-In-SnapYT.App_2stage_rfdetr_small.mp4` |
| RF-DETR-S (small) -> RF-DETR-S (small) | sequential | 1800 | 292.71 | 467.1 |  |  | 3.948 | 1.95 | 94.8% |  |  | `Traffic-Flow-In-SnapYT.App_2stage_self_rfdetr_small.mp4` |
| RF-DETR-S TensorRT FP16 -> RF-DETR-S TensorRT FP16 | sequential | 3600 | 75.44 | 124.01 | 7.38 |  | 3.947 | 1.948 | 94.7% |  |  | `Traffic-Flow-In-SnapYT.App_2stage_self_rfdetr_small_tensorrt_fp16.mp4` |
| RF-DETR-S TensorRT FP16 x2 (2-lane GPU pipeline) | nvdec + 2 lane(s) + CUDA graphs + nvenc encoder process | 3600 | 101.3 | 134.6 | 19.6 | 98% | 3.935 | 1.958 | 95.1% |  |  | `Traffic-Flow-In-SnapYT.App_pipeline_nvdec_2lane_graphs.mp4` |
| RF-DETR-S x2 + SVTRv2-T OCR TensorRT FP16 (2-lane GPU pipeline) | nvdec + 2 lane(s) + CUDA graphs + nvenc encoder process | 3600 | 158.68 | 267.66 | 11.98 | 74% | 3.935 | 1.943 | 94.8% | 41 | 74 | `Traffic-Flow-In-SnapYT.App_pipeline_nvdec_2lane_graphs_ocr.mp4` |
