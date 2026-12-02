"""Export the fine-tuned RF-DETR checkpoint to a TensorRT engine (FP16 by default).

The engine is built with a dynamic batch dimension (1 .. ``--max-batch``) because the
two-stage pipeline calls the model with batch 1 (whole frame) and then with a batch of vehicle
crops. The spatial input size is fixed at the model resolution (512 for RF-DETR-S).

Requires the TensorRT extra matching the driver's CUDA version, e.g. for CUDA 12 drivers:
``pip install "rfdetr[tensorrt]" "tensorrt-cu12<11"`` (the default ``tensorrt`` wheel
targets CUDA 13, which needs driver >= 580).

Example:
    python scripts/export_trt.py --checkpoint runs/rfdetr/small/checkpoint_best_total.pth

Output: ``<out>/`` with the intermediate ONNX graph and the ``.engine`` file. Engines are
specific to the GPU model and TensorRT version they were built with.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/rfdetr/small/checkpoint_best_total.pth"),
        help="Fine-tuned RF-DETR checkpoint.",
    )
    p.add_argument(
        "--size",
        default="small",
        choices=("nano", "small", "medium"),
        help="RF-DETR model size of the checkpoint (nano, small, medium).",
    )
    p.add_argument("--fp32", action="store_true", help="Build an FP32 engine instead of FP16.")
    p.add_argument("--max-batch", type=int, default=8, help="Largest batch the engine accepts.")
    p.add_argument("--opt-batch", type=int, default=4, help="Batch the engine is tuned for.")
    p.add_argument(
        "--out", type=Path, default=None, help="Default: weights/export/rfdetr_<size>_<prec>."
    )
    return p.parse_args()


def main() -> None:  # noqa: D103 - CLI entry point documented in the module docstring
    args = parse_args()
    import rfdetr

    precision = "fp32" if args.fp32 else "fp16"
    out = args.out or Path("weights/export") / f"rfdetr_{args.size}_{precision}"
    model = getattr(rfdetr, f"RFDETR{args.size.capitalize()}")(
        pretrain_weights=str(args.checkpoint)
    )
    t0 = time.perf_counter()
    engine = model.export(
        output_dir=str(out),
        format="tensorrt",
        fp16=not args.fp32,
        dynamic_batch=True,
        batch_size=args.opt_batch,
        max_batch_size=args.max_batch,
        verbose=False,
    )
    print(f"{precision.upper()} engine: {engine}  ({time.perf_counter() - t0:.0f} s)")
    for f in sorted(Path(out).iterdir()):
        print(f"  {f.name:40s} {f.stat().st_size / 1e6:8.1f} MB")


if __name__ == "__main__":
    main()
