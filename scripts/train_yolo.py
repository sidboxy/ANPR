"""Fine-tune an Ultralytics YOLO detector (baseline) on the car + plate dataset.

Defaults are chosen for a 4 GB GPU and for this dataset:

* ``imgsz 640``, batch 8, AMP: fits in 4 GB with YOLO11s.
* ``scale 0.5`` + mosaic: every training car is "large", so scale/mosaic augmentation is what
  exposes the model to smaller vehicles and plates.
* ``close_mosaic 10``: the last epochs train on un-mosaicked images (the test distribution).
* ``patience 25``: early stopping on validation fitness (0.1 mAP50 + 0.9 mAP50-95).

Example:
    python scripts/train_yolo.py --model yolo11s.pt --epochs 100
"""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--data",
        type=Path,
        default=Path("data/processed/np1_car_clean/dataset.yaml"),
        help="Dataset YAML of the YOLO-format dataset.",
    )
    p.add_argument("--model", default="yolo11s.pt", help="COCO-pretrained weights to start from.")
    p.add_argument(
        "--weights-dir",
        type=Path,
        default=Path("weights"),
        help="Folder for the downloaded pretrained weights.",
    )
    p.add_argument("--epochs", type=int, default=100, help="Training epochs.")
    p.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    p.add_argument("--batch", type=int, default=8, help="Batch size.")
    p.add_argument("--patience", type=int, default=25, help="Early-stopping patience in epochs.")
    p.add_argument(
        "--scale",
        type=float,
        default=0.5,
        help="Random scale augmentation gain (0.5 = 0.5x to 1.5x).",
    )
    p.add_argument("--workers", type=int, default=2, help="Data-loader worker processes.")
    p.add_argument("--device", default="0", help="CUDA device index, or cpu.")
    p.add_argument(
        "--project", type=Path, default=Path("runs/yolo"), help="Parent folder of the run folders."
    )
    p.add_argument("--name", default=None, help="Run name (default: model stem).")
    p.add_argument("--seed", type=int, default=42, help="Random seed.")
    return p.parse_args()


def main() -> None:  # noqa: D103 - CLI entry point documented in the module docstring
    args = parse_args()
    from ultralytics import YOLO
    from ultralytics.utils.downloads import attempt_download_asset

    args.weights_dir.mkdir(parents=True, exist_ok=True)
    local = args.weights_dir / args.model
    model = YOLO(attempt_download_asset(str(local)))  # downloads into weights/ if missing
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        scale=args.scale,
        close_mosaic=10,
        workers=args.workers,
        device=args.device,
        project=str(args.project.resolve()),
        name=args.name or Path(args.model).stem,
        exist_ok=True,
        seed=args.seed,
        deterministic=True,
        amp=True,
        plots=True,
    )
    print(f"Best weights: {Path(model.trainer.best)}")


if __name__ == "__main__":
    main()
