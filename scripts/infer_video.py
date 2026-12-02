"""Run the fine-tuned YOLO and/or RF-DETR detectors on a video and save annotated copies.

Example:
    python scripts/infer_video.py --video data/raw/videos/Traffic-Flow-In-SnapYT.App.mp4 \
        --yolo runs/yolo/yolo11s/weights/best.pt \
        --rfdetr runs/rfdetr/small/checkpoint_best_total.pth

Output (in ``--out``, default ``results/<video stem>/``):

* ``<video>_<model>.mp4``: annotated video (car = blue, plate = amber, score on each box);
* ``<video>_<model>_samples/``: a few annotated frames as JPG (for reports);
* ``summary.json`` / ``summary.md``: frames, latency, detections per frame, per model.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

from anpr.data import analysis as eda  # noqa: E402 - after the encoding fix
from anpr.inference.video import run_video, update_summary  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--video",
        type=Path,
        default=Path("data/raw/videos/Traffic-Flow-In-SnapYT.App.mp4"),
        help="Input video.",
    )
    p.add_argument("--yolo", type=Path, default=None, help="Ultralytics weights (best.pt).")
    p.add_argument("--rfdetr", type=Path, default=None, help="RF-DETR checkpoint (.pth).")
    p.add_argument(
        "--rfdetr-size",
        default="small",
        help="RF-DETR model size of the checkpoint (nano, small, medium).",
    )
    p.add_argument(
        "--no-pre-resize",
        action="store_true",
        help="RF-DETR: let the model resize inputs itself (slow for 4K frames and large crops).",
    )
    p.add_argument(
        "--data",
        type=Path,
        default=Path("data/processed/np1_car_clean"),
        help="Dataset whose dataset.yaml provides the class names.",
    )
    p.add_argument(
        "--conf",
        type=float,
        default=0.4,
        help="Minimum detection confidence (plates in two-stage mode).",
    )
    p.add_argument("--imgsz", type=int, default=640, help="YOLO inference size.")
    p.add_argument("--no-half", action="store_true", help="FP32 instead of FP16 (YOLO).")
    p.add_argument("--max-width", type=int, default=1920, help="Output width cap (0 = source).")
    p.add_argument("--stride", type=int, default=1, help="Process every N-th frame.")
    p.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Stop after this many processed frames (default: whole video).",
    )
    p.add_argument("--samples", type=int, default=4, help="Annotated JPG frames to keep.")
    p.add_argument("--out", type=Path, default=None, help="Default: results/<video stem>.")
    g = p.add_argument_group("two-stage pipeline (vehicle crops from the full-resolution frame)")
    g.add_argument("--two-stage", action="store_true", help="Run the models as plate detectors.")
    g.add_argument(
        "--vehicle-source",
        choices=("self", "coco"),
        default="self",
        help="Stage-1 car detector: 'self' = the same fine-tuned model (car class) on the whole "
        "frame; 'coco' = COCO-pretrained --vehicle-weights.",
    )
    g.add_argument("--vehicle-weights", default="weights/yolo11s.pt", help="For 'coco'.")
    g.add_argument(
        "--vehicle-imgsz",
        type=int,
        default=960,
        help="Inference size of the COCO vehicle detector (--vehicle-source coco).",
    )
    g.add_argument(
        "--vehicle-conf", type=float, default=0.4, help="Minimum stage-1 car confidence."
    )
    g.add_argument(
        "--vehicle-classes",
        nargs="+",
        default=["car", "truck"],
        help="COCO vehicle classes to search (COCO often calls SUVs/vans 'truck').",
    )
    g.add_argument("--min-vehicle-width", type=int, default=300, help="Source pixels.")
    g.add_argument("--pad", type=float, default=0.1, help="Crop padding (fraction per side).")
    return p.parse_args()


def _runtime_tag(weights: Path) -> str:
    """File-name tag for exported artifacts, e.g. ``_tensorrt_fp16`` (empty for checkpoints)."""
    from anpr.detection.trained import EXPORT_SUFFIXES, export_label

    if weights.suffix.lower() not in EXPORT_SUFFIXES:
        return ""
    return "_" + export_label(weights).lower().replace(" ", "_")


def _two_stage(make_plate_detector, args: argparse.Namespace):
    """Return a factory wrapping a fine-tuned model in the two-stage pipeline."""

    def make():
        from anpr.classes import COCO_TO_UNIFIED
        from anpr.detection.pretrained import DetectorConfig, PretrainedVehicleDetector
        from anpr.inference.two_stage import (
            FineTunedVehicleSource,
            TwoStageConfig,
            TwoStageDetector,
        )

        config = TwoStageConfig(
            vehicle_conf=args.vehicle_conf, min_vehicle_width=args.min_vehicle_width, pad=args.pad
        )
        plate_model = make_plate_detector()
        if args.vehicle_source == "self":  # one model, both stages
            vehicles = FineTunedVehicleSource(plate_model, conf=args.vehicle_conf)
            return TwoStageDetector(vehicles, plate_model, config)

        wanted = {i: n for i, n in COCO_TO_UNIFIED.items() if n in args.vehicle_classes}
        vehicles = PretrainedVehicleDetector(
            DetectorConfig(
                name=Path(args.vehicle_weights).stem,
                weights=str(args.vehicle_weights),
                conf=args.vehicle_conf,
                imgsz=args.vehicle_imgsz,
                half=not args.no_half,
                class_map=wanted,
            )
        )
        return TwoStageDetector(vehicles, plate_model, config)

    return make


def main() -> None:  # noqa: D103 - CLI entry point documented in the module docstring
    args = parse_args()
    if not (args.yolo or args.rfdetr):
        raise SystemExit("Pass --yolo and/or --rfdetr.")
    from anpr.detection.trained import RfdetrDetector, UltralyticsDetector

    class_names = eda.load_class_names(args.data)
    out_dir = args.out or Path("results") / args.video.stem
    factories = []
    if args.yolo:
        factories.append(
            (
                "yolo11s",
                lambda: UltralyticsDetector(args.yolo, imgsz=args.imgsz, half=not args.no_half),
            )
        )
    if args.rfdetr:
        factories.append(
            (
                f"rfdetr_{args.rfdetr_size}{_runtime_tag(args.rfdetr)}",
                lambda: RfdetrDetector(
                    args.rfdetr, args.rfdetr_size, pre_resize=not args.no_pre_resize
                ),
            )
        )
    if args.two_stage:
        prefix = "2stage_self" if args.vehicle_source == "self" else "2stage"
        factories = [(f"{prefix}_{tag}", _two_stage(make, args)) for tag, make in factories]

    runs = []
    for tag, make in factories:  # one model in memory at a time (4 GB GPU)
        detector = make()
        out_path = out_dir / f"{args.video.stem}_{tag}.mp4"
        print(f"{detector.name}: {args.video.name} -> {out_path}")
        stats = run_video(
            detector,
            args.video,
            out_path,
            class_names,
            conf=args.conf,
            max_width=args.max_width or None,
            max_frames=args.max_frames,
            stride=args.stride,
            n_samples=args.samples,
        )
        print(json.dumps(stats.to_dict(), indent=2))
        runs.append(stats.to_dict())
        del detector

    print(f"Summary: {update_summary(out_dir, runs)}")


if __name__ == "__main__":
    main()
