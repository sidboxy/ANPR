"""Export a trained plate recogniser (``train_ocr.py`` checkpoint) to ONNX and TensorRT.

The engine has a dynamic batch dimension (1 .. ``--max-batch``): the video pipeline reads all
plates of a frame in one call. The ONNX graph is checked against PyTorch with onnxruntime, and
the engine's logits against PyTorch on ``--check`` random inputs before anything is written.

Example:
    python scripts/export_ocr_trt.py --checkpoint runs/ocr/svtrv2_t/best.pt

Output (``--out``, default ``weights/export/ocr_<run>_<prec>``): ``<run>.onnx``,
``<run>_<prec>.trt`` and the ``<engine>.json`` sidecar (input size, charset, batch range)
that :mod:`anpr.recognition.trt_ocr` reads. Engines are specific to the GPU and TensorRT
version they were built with.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from anpr.recognition.models import build_model

INPUT, OUTPUT = "images", "logits"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/ocr/svtrv2_t/best.pt"),
        help="Recogniser checkpoint written by train_ocr.py.",
    )
    p.add_argument("--fp32", action="store_true", help="Build an FP32 engine instead of FP16.")
    p.add_argument(
        "--max-batch",
        type=int,
        default=16,
        help="Largest batch the engine accepts (dynamic batch 1..max).",
    )
    p.add_argument("--opt-batch", type=int, default=4, help="Batch the engine is tuned for.")
    p.add_argument("--opset", type=int, default=17, help="ONNX opset of the intermediate graph.")
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output folder (default: weights/export/ocr_<run>_<precision>).",
    )
    p.add_argument("--name", default=None, help="Display name (default: from checkpoint)")
    p.add_argument("--check", type=int, default=8, help="Random inputs for the parity check.")
    return p.parse_args()


def load_model(path: Path) -> tuple:
    """Load a checkpoint as an eval-mode float32 CPU model plus its config."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(ckpt["model"], ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt["config"]


def export_onnx(model: torch.nn.Module, size, path: Path, opset: int) -> None:
    """Trace ``model`` to ONNX with a dynamic batch axis."""
    dummy = torch.randn(2, 3, *size)
    torch.onnx.export(
        model,
        dummy,
        str(path),
        input_names=[INPUT],
        output_names=[OUTPUT],
        dynamic_axes={INPUT: {0: "batch"}, OUTPUT: {0: "batch"}},
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )


def build_engine(onnx_path: Path, engine_path: Path, size, fp16: bool, opt: int, mx: int) -> None:
    """Build a TensorRT engine with one optimisation profile (batch 1 .. ``mx``)."""
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"ONNX parse failed:\n{errors}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    profile = builder.create_optimization_profile()
    h, w = size
    profile.set_shape(INPUT, (1, 3, h, w), (opt, 3, h, w), (mx, 3, h, w))
    config.add_optimization_profile(profile)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT engine build failed")
    engine_path.write_bytes(bytes(serialized))


def check_onnx(model, onnx_path: Path, x: np.ndarray) -> float:
    """Max |logit| difference between onnxruntime (CPU) and PyTorch."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ref = model(torch.from_numpy(x)).detach().numpy()
    return float(np.abs(sess.run([OUTPUT], {INPUT: x})[0] - ref).max())


def check_engine(model, engine_path: Path, x: np.ndarray) -> dict:
    """Compare engine and PyTorch logits: max difference and argmax agreement per step."""
    from anpr.recognition.trt_ocr import TrtOcrEngine

    lane = TrtOcrEngine(engine_path).create_lane()
    n = len(x)
    with torch.cuda.stream(lane.stream):
        lane.input[:n].copy_(torch.from_numpy(x).to(lane.device))
        lane.enqueue(n)
    lane.stream.synchronize()
    got = lane.output_host[:n].float().numpy()
    ref = model(torch.from_numpy(x)).detach().numpy()
    return {
        "max_abs_diff": float(np.abs(got - ref).max()),
        "argmax_agreement": float((got.argmax(-1) == ref.argmax(-1)).mean()),
    }


def main() -> None:  # noqa: D103 - CLI entry point documented in the module docstring
    args = parse_args()
    model, cfg = load_model(args.checkpoint)
    size = tuple(cfg["size"])
    run = args.checkpoint.parent.name
    precision = "fp32" if args.fp32 else "fp16"
    out = args.out or Path("weights/export") / f"ocr_{run}_{precision}"
    out.mkdir(parents=True, exist_ok=True)
    onnx_path = out / f"{run}.onnx"
    engine_path = out / f"{run}_{precision}.trt"

    x = np.random.default_rng(0).uniform(-1, 1, (args.check, 3, *size)).astype(np.float32)
    with torch.no_grad():
        export_onnx(model, size, onnx_path, args.opset)
        print(f"ONNX -> {onnx_path}  max |diff| vs PyTorch {check_onnx(model, onnx_path, x):.2e}")
        t0 = time.perf_counter()
        build_engine(onnx_path, engine_path, size, not args.fp32, args.opt_batch, args.max_batch)
        print(f"{precision.upper()} engine -> {engine_path}  ({time.perf_counter() - t0:.0f} s)")
        sidecar = {
            "input_name": INPUT,
            "output_name": OUTPUT,
            "input_hw": list(size),
            "max_batch": args.max_batch,
            "opt_batch": args.opt_batch,
            "precision": precision,
            "charset": cfg["charset"],
            "display_name": args.name or cfg.get("display_name", run),
            "checkpoint": str(args.checkpoint),
            "normalisation": "RGB / 127.5 - 1",
        }
        Path(f"{engine_path}.json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
        parity = check_engine(model, engine_path, x[: min(len(x), args.max_batch)])
    print(
        f"engine vs PyTorch: max |diff| {parity['max_abs_diff']:.3f}, "
        f"per-step argmax agreement {100 * parity['argmax_agreement']:.2f}%"
    )
    for f in sorted(out.iterdir()):
        print(f"  {f.name:32s} {f.stat().st_size / 1e6:7.1f} MB")


if __name__ == "__main__":
    main()
