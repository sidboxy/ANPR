"""Fine-tune RF-DETR (default: Small) on the car + plate dataset (COCO layout).

RF-DETR is a real-time DETR: DINOv2 ViT backbone + lightweight deformable decoder, trained with
one-to-one (Hungarian) matching, so it predicts one box per object and needs no NMS.

Defaults are chosen for a 4 GB GPU:

* batch 4 x gradient accumulation 4 = effective batch 16 (the reference recipe); peak memory
  measured at 1.4 GB with batch 2, so batch 4 fits in 4 GB;
* gradient checkpointing on (trades compute for activation memory);
* resolution 512 (RF-DETR-S native; must be divisible by 32);
* multi-scale training kept on, *expanded* scales off (they enlarge images beyond 512 and
  are the main source of out-of-memory spikes);
* ``checkpoint_interval`` = epochs, so only the best/last checkpoints are written (disk).

Example:
    python scripts/train_rfdetr.py --epochs 50
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# RF-DETR prints rich tables; the Windows cp1252 console/log encoding cannot render them.
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/processed/np1_car_coco"),
        help="COCO-layout dataset (export_coco.py output).",
    )
    p.add_argument(
        "--size", default="small", choices=("nano", "small", "medium"), help="RF-DETR model size."
    )
    p.add_argument(
        "--weights-dir",
        type=Path,
        default=Path("weights"),
        help="Folder for the downloaded pretrained weights.",
    )
    p.add_argument("--epochs", type=int, default=50, help="Maximum training epochs.")
    p.add_argument("--batch", type=int, default=4, help="Batch size per step.")
    p.add_argument(
        "--grad-accum",
        type=int,
        default=4,
        help="Gradient accumulation steps (effective batch = batch x grad-accum).",
    )
    p.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate (decoder; the backbone uses the library's encoder rate).",
    )
    p.add_argument("--resolution", type=int, default=None, help="Default: model native.")
    p.add_argument("--patience", type=int, default=10, help="Early-stopping patience (epochs).")
    p.add_argument("--workers", type=int, default=2, help="Data-loader worker processes.")
    p.add_argument(
        "--no-grad-checkpointing",
        action="store_true",
        help="Disable gradient checkpointing (faster, more GPU memory).",
    )
    p.add_argument("--output", type=Path, default=None, help="Default: runs/rfdetr/<size>.")
    p.add_argument("--seed", type=int, default=42, help="Random seed.")
    return p.parse_args()


def main() -> None:  # noqa: D103 - CLI entry point documented in the module docstring
    args = parse_args()
    import rfdetr

    model_cls = getattr(rfdetr, f"RFDETR{args.size.capitalize()}")
    args.weights_dir.mkdir(parents=True, exist_ok=True)
    model = model_cls(
        pretrain_weights=str(args.weights_dir / f"rf-detr-{args.size}.pth"),
        gradient_checkpointing=not args.no_grad_checkpointing,
    )
    output = args.output or Path("runs/rfdetr") / args.size
    train_kwargs = {
        "dataset_dir": str(args.dataset),
        "output_dir": str(output),
        "epochs": args.epochs,
        "batch_size": args.batch,
        "grad_accum_steps": args.grad_accum,
        "lr": args.lr,
        "num_workers": args.workers,
        "expanded_scales": False,
        "early_stopping": True,
        "early_stopping_patience": args.patience,
        "checkpoint_interval": args.epochs,
        "seed": args.seed,
        "progress_bar": "tqdm",
        "tensorboard": True,
    }
    if args.resolution:
        train_kwargs["resolution"] = args.resolution
    model.train(**train_kwargs)
    print(f"Checkpoints in {output}")


if __name__ == "__main__":
    main()
