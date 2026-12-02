"""Auto-label vehicles in a plate-only Pascal-VOC dataset using pretrained COCO detectors.

Example:
    python scripts/autolabel_vehicles.py --src data/raw/NP_1 \
        --out data/processed/np1

Outputs (under ``--out``):
    images/            copies of the source images, renamed to unique ids
    labels/            YOLO labels: vehicles (car, two_wheeler, bus, truck) + plate
    manifest.csv       one row per image: plate text, owner vehicle, tier, reasons
    summary.json       tier counts, review reasons, data-quality issues
    review/<tier>/     overlays for images that need a human look
    cache/             raw per-model detections (delete to force re-inference)
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from anpr.data.autolabel import TierConfig
from anpr.data.autolabel_pipeline import AutoLabelConfig, run_autolabel
from anpr.detection.pretrained import DetectorConfig, PretrainedVehicleDetector


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--src", type=Path, required=True, help="Source dataset root (read-only).")
    p.add_argument("--out", type=Path, default=Path("data/processed/np1"), help="Output dir.")
    p.add_argument(
        "--weights-dir",
        type=Path,
        default=Path("weights"),
        help="Where pretrained weights are stored / downloaded.",
    )
    p.add_argument(
        "--models",
        nargs="+",
        default=["yolo11x", "rtdetr-x"],
        help="Ultralytics COCO models to ensemble.",
    )
    p.add_argument("--imgsz", type=int, default=640, help="Inference size.")
    p.add_argument("--conf", type=float, default=0.2, help="Per-model confidence floor.")
    p.add_argument("--tta", action="store_true", help="Test-time augmentation for YOLO models.")
    p.add_argument("--device", default=None, help="Torch device, e.g. 0 or cpu.")
    p.add_argument("--fuse-iou", type=float, default=0.55, help="Cross-model fusion IoU.")
    p.add_argument("--keep-score", type=float, default=0.25, help="Min fused score to keep.")
    p.add_argument("--accept-score", type=float, default=0.5, help="Min owner score to accept.")
    p.add_argument(
        "--min-containment",
        type=float,
        default=0.8,
        help="Min fraction of plate inside its vehicle.",
    )
    p.add_argument("--limit", type=int, default=None, help="Process only N images (smoke test).")
    p.add_argument("--no-review-images", action="store_true", help="Skip review overlays.")
    return p.parse_args()


def main() -> None:
    """Run auto-labelling from the command line."""
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args.weights_dir.mkdir(parents=True, exist_ok=True)

    detectors = [
        PretrainedVehicleDetector(
            DetectorConfig(
                name=name,
                weights=str(args.weights_dir / f"{name}.pt"),
                conf=args.conf,
                imgsz=args.imgsz,
                augment=args.tta and "rtdetr" not in name,
                device=args.device,
            )
        )
        for name in args.models
    ]
    config = AutoLabelConfig(
        src_root=args.src,
        out_dir=args.out,
        fuse_iou=args.fuse_iou,
        tiers=TierConfig(
            keep_score=args.keep_score,
            accept_score=args.accept_score,
            min_containment=args.min_containment,
        ),
        save_review_images=not args.no_review_images,
        limit=args.limit,
    )
    manifest = run_autolabel(config, detectors)
    summary = json.loads((args.out / "summary.json").read_text(encoding="utf-8"))
    print(f"\nProcessed {len(manifest)} images -> {args.out}")
    print("Tiers:", summary["tiers"])
    print("Plate owner class:", summary["owner_class"])
    print("Review reasons:", summary["review_reasons"])
    print("Data issues:", summary["data_issues"])


if __name__ == "__main__":
    main()
