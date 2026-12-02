"""Evaluate fine-tuned detectors on the same COCO test set and write a comparison report.

Metrics per model:
    * COCO AP50-95 / AP50 / AP75, overall and per class (pycocotools)
    * precision / recall / F1 per class at ``--conf`` (deployment operating point)
    * plate image recall: share of test images whose plate is found (input to OCR)
    * latency: mean / p95 ms per image at batch 1 on this machine (pre/post-processing included)

Example:
    python scripts/evaluate_detectors.py \
        --yolo runs/yolo/yolo11s/weights/best.pt \
        --rfdetr runs/rfdetr/small/checkpoint_best_total.pth
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from anpr.data.autolabel_pipeline import read_image
from anpr.evaluation.metrics import coco_metrics, image_recall, threshold_metrics
from anpr.utils.report import df_to_markdown


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--split-dir",
        type=Path,
        default=Path("data/processed/np1_car_coco/test"),
        help="Folder with the images and _annotations.coco.json of the evaluated split.",
    )
    p.add_argument("--yolo", type=Path, nargs="*", default=[], help="Ultralytics best.pt files.")
    p.add_argument("--rfdetr", type=Path, nargs="*", default=[], help="RF-DETR checkpoints.")
    p.add_argument(
        "--rfdetr-size",
        default="small",
        help="RF-DETR model size of the checkpoints (nano, small, medium).",
    )
    p.add_argument(
        "--trt-direct",
        type=Path,
        nargs="*",
        default=[],
        help="RF-DETR TensorRT engines run by anpr.inference.trt_runner (GPU preprocessing).",
    )
    p.add_argument(
        "--pre-resize",
        action="store_true",
        help="RF-DETR: resize to the model resolution with OpenCV before inference (faster).",
    )
    p.add_argument("--imgsz", type=int, default=640, help="YOLO inference size.")
    p.add_argument("--conf", type=float, default=0.5, help="Operating-point confidence.")
    p.add_argument(
        "--warmup", type=int, default=10, help="Untimed warm-up images before latency is measured."
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path("reports/model_eval"),
        help="Report folder (model_comparison.md, summary.csv, per_class.csv).",
    )
    return p.parse_args()


def run_model(model, gt: dict, split_dir: Path, warmup: int) -> Dict[str, object]:
    """Predict every image; return COCO-format detections and per-image latencies (ms)."""
    images = [(im["id"], read_image(split_dir / im["file_name"])) for im in gt["images"]]
    for _, image in images[:warmup]:
        model.predict(image)
    detections: List[dict] = []
    latencies: List[float] = []
    for image_id, image in images:
        start = time.perf_counter()
        preds = model.predict(image, conf=0.001)
        latencies.append((time.perf_counter() - start) * 1000)
        for p in preds:
            x1, y1, x2, y2 = p.box
            detections.append(
                {
                    "image_id": image_id,
                    "category_id": p.class_id,
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": p.score,
                }
            )
    return {"detections": detections, "latency_ms": latencies}


def main() -> None:  # noqa: D103 - CLI entry point documented in the module docstring
    args = parse_args()
    from anpr.detection.trained import RfdetrDetector, UltralyticsDetector

    gt = json.loads((args.split_dir / "_annotations.coco.json").read_text(encoding="utf-8"))
    models = [UltralyticsDetector(w, imgsz=args.imgsz) for w in args.yolo] + [
        RfdetrDetector(w, size=args.rfdetr_size, pre_resize=args.pre_resize) for w in args.rfdetr
    ]
    if args.trt_direct:
        from anpr.inference.trt_runner import TrtDetector

        models += [TrtDetector(w) for w in args.trt_direct]
    if not models:
        raise SystemExit("Give at least one --yolo, --rfdetr or --trt-direct model.")
    args.out.mkdir(parents=True, exist_ok=True)

    summary, per_class = [], []
    for model in models:
        print(f"Evaluating {model.name} on {len(gt['images'])} images ...")
        run = run_model(model, gt, args.split_dir, args.warmup)
        dets, lat = run["detections"], np.asarray(run["latency_ms"])
        slug = re.sub(r"[^a-z0-9]+", "_", model.name.lower()).strip("_")
        (args.out / f"detections_{slug}.json").write_text(json.dumps(dets), encoding="utf-8")
        coco = coco_metrics(gt, dets)
        at_conf = threshold_metrics(gt, dets, conf=args.conf)
        summary.append(
            {
                "model": model.name,
                "AP50-95": coco["all"]["AP50-95"],
                "AP50": coco["all"]["AP50"],
                "AP75": coco["all"]["AP75"],
                "plate AP50-95": coco["plate"]["AP50-95"],
                "car AP50-95": coco["car"]["AP50-95"],
                f"plate image recall @{args.conf}": image_recall(gt, dets, "plate", args.conf),
                "latency ms (mean)": float(lat.mean()),
                "latency ms (p95)": float(np.percentile(lat, 95)),
            }
        )
        for cls, m in at_conf.items():
            per_class.append(
                {
                    "model": model.name,
                    "class": cls,
                    "AP50-95": coco[cls]["AP50-95"],
                    "AP50": coco[cls]["AP50"],
                    "AP_small": coco[cls]["AP_small"],
                    "AP_medium": coco[cls]["AP_medium"],
                    "AP_large": coco[cls]["AP_large"],
                    **{k: v for k, v in m.items()},
                }
            )

    summary_df = pd.DataFrame(summary).set_index("model")
    per_class_df = pd.DataFrame(per_class).set_index(["model", "class"])
    summary_df.to_csv(args.out / "summary.csv")
    per_class_df.to_csv(args.out / "per_class.csv")
    md = [
        "# Detector comparison (test split)",
        "",
        f"Test split: `{args.split_dir}` ({len(gt['images'])} images, "
        f"{len(gt['annotations'])} boxes). Precision/recall/F1 at confidence {args.conf}, "
        "IoU 0.5. Latency: batch 1, this machine, pre/post-processing included. "
        "COCO size APs are -1 where the test set has no objects of that size.",
        "",
        df_to_markdown(summary_df, 3),
        "",
        "## Per class",
        "",
        df_to_markdown(per_class_df.reset_index(level="class"), 3),
        "",
    ]
    (args.out / "model_comparison.md").write_text("\n".join(md), encoding="utf-8")
    print(df_to_markdown(summary_df, 3))
    print(f"\nReport: {args.out / 'model_comparison.md'}")


if __name__ == "__main__":
    main()
