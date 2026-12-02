"""Run the optimised GPU pipeline (NVDEC + multi-stream TensorRT, RF-DETR used twice) on a video.

See :mod:`anpr.inference.gpu_pipeline` for the architecture. Results are merged into the same
``results/<video>/summary.md`` as ``scripts/infer_video.py``, so the sequential reference and
the pipeline can be compared directly.

Example:
    python scripts/run_pipeline.py --lanes 2  # default video: data/raw/videos/

Outputs: annotated ``.mp4`` (car track ids + voted plates), per-frame ``.jsonl`` (boxes, readings,
track ids), ``_plates.csv`` (one row per car: final plate, support, best reading) and sample
frames.

Ablation (no output video, short segment):
    python scripts/run_pipeline.py --video traffic.mp4 --lanes 1 --max-frames 600 --no-video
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

from anpr.inference.video import update_summary  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--video",
        type=Path,
        default=Path("data/raw/videos/Traffic-Flow-In-SnapYT.App.mp4"),
        help="Input video.",
    )
    p.add_argument(
        "--engine",
        type=Path,
        default=Path("weights/export/rfdetr_small_fp16/rfdetr-small_fp16.trt"),
        help="RF-DETR TensorRT engine (scripts/export_trt.py).",
    )
    p.add_argument(
        "--ocr-engine",
        type=Path,
        default=Path("weights/export/ocr_svtrv2_t_fp16/svtrv2_t_fp16.trt"),
        help="Plate recogniser engine (scripts/export_ocr_trt.py).",
    )
    p.add_argument("--no-ocr", action="store_true", help="Detection only (no plate reading).")
    p.add_argument(
        "--region", default="GB", help="Plate format for voting (GB, IN, VN; 'none' = off)."
    )
    p.add_argument(
        "--track-iou", type=float, default=0.3, help="Minimum IoU to continue a car track."
    )
    p.add_argument(
        "--track-max-missed",
        type=int,
        default=30,
        help="Frames a car track survives without a detection.",
    )
    p.add_argument("--lanes", type=int, default=2, help="Concurrent CUDA-stream lanes.")
    p.add_argument(
        "--decoder",
        choices=("nvdec", "opencv"),
        default="nvdec",
        help="nvdec: GPU hardware decode; opencv: CPU decode with pinned upload.",
    )
    p.add_argument("--no-cuda-graphs", action="store_true", help="Plain TensorRT enqueue.")
    p.add_argument(
        "--encoder",
        choices=("nvenc", "cpu"),
        default="nvenc",
        help="nvenc: GPU hardware H.264; cpu: OpenCV MPEG-4.",
    )
    p.add_argument(
        "--vehicle-conf", type=float, default=0.4, help="Minimum stage-1 car confidence."
    )
    p.add_argument(
        "--plate-conf", type=float, default=0.4, help="Minimum stage-2 plate confidence."
    )
    p.add_argument(
        "--min-vehicle-width",
        type=int,
        default=300,
        help="Cars narrower than this (source px) are not searched for plates.",
    )
    p.add_argument(
        "--pad",
        type=float,
        default=0.1,
        help="Car crop padding per side, as a fraction of the car box.",
    )
    p.add_argument("--stride", type=int, default=1, help="Process every N-th frame.")
    p.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Stop after this many processed frames (default: whole video).",
    )
    p.add_argument("--max-width", type=int, default=1920, help="Output video width.")
    p.add_argument("--no-video", action="store_true", help="Skip drawing/encoding the video.")
    p.add_argument("--samples", type=int, default=6, help="Annotated frames saved as JPG.")
    p.add_argument("--out", type=Path, default=None, help="Default: results/<video stem>.")
    p.add_argument("--tag", default=None, help="Output name suffix (default: pipeline config).")
    p.add_argument("--no-summary", action="store_true", help="Do not add the run to summary.md.")
    return p.parse_args()


def main() -> None:  # noqa: D103 - CLI entry point documented in the module docstring
    args = parse_args()
    from anpr.inference.gpu_pipeline import GpuVideoPipeline, PipelineConfig

    config = PipelineConfig(
        lanes=args.lanes,
        decoder=args.decoder,
        vehicle_conf=args.vehicle_conf,
        plate_conf=args.plate_conf,
        min_vehicle_width=args.min_vehicle_width,
        pad=args.pad,
        stride=args.stride,
        max_frames=args.max_frames,
        out_width=args.max_width,
        write_video=not args.no_video,
        cuda_graphs=not args.no_cuda_graphs,
        encoder=args.encoder,
        plate_region=None if args.region.lower() == "none" else args.region.upper(),
        track_iou=args.track_iou,
        track_max_missed=args.track_max_missed,
    )
    out_dir = args.out or Path("results") / args.video.stem
    graphs = "" if args.no_cuda_graphs else "_graphs"
    ocr = "" if args.no_ocr else "_ocr"
    tag = args.tag or f"pipeline_{args.decoder}_{args.lanes}lane{graphs}{ocr}"
    out_path = out_dir / f"{args.video.stem}_{tag}.mp4"
    pipeline = GpuVideoPipeline(
        args.engine, config, ocr_engine_path=None if args.no_ocr else args.ocr_engine
    )
    print(f"{pipeline.name}: {args.video.name} -> {out_path}")
    stats = pipeline.run(args.video, out_path, n_samples=args.samples)
    print(json.dumps(stats.to_dict(), indent=2))
    if not args.no_summary:
        print(f"Summary: {update_summary(out_dir, [stats.to_dict()])}")


if __name__ == "__main__":
    main()
