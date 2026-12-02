"""Evaluate a plate recogniser on the OCR dataset (NP_1 + CarLongPlate, by source).

Zero-shot engines run in the Python 3.9 environment (PaddleOCR / EasyOCR installed there):

    python scripts/evaluate_ocr.py --engine paddle
    python scripts/evaluate_ocr.py --engine paddle-det
    python scripts/evaluate_ocr.py --engine easyocr

Trained checkpoints and the pretrained SVTRv2 run in the Python 3.12 environment:

    python scripts/evaluate_ocr.py --engine checkpoint --checkpoint runs/ocr/crnn/best.pt
    python scripts/evaluate_ocr.py --engine svtrv2-pretrained
    python scripts/evaluate_ocr.py --engine trt --trt-engine weights/export/<run>/<x>.trt

Outputs (in --out/<model>): predictions.csv, metrics.json, failures_<source>.jpg; the table of
all evaluated models is rebuilt in --out/summary.md. After changing the post-processing,
``--rescore`` re-scores every saved predictions.csv without running the models again.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm

from anpr.data.plate_text import normalize_plate
from anpr.recognition.crops import crop_box, eval_crop
from anpr.recognition.evaluation import (
    add_postprocessed,
    failure_gallery,
    score_predictions,
    update_summary,
    write_report,
)

ENGINES = ("paddle", "paddle-det", "easyocr", "checkpoint", "svtrv2-pretrained", "trt")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--engine",
        choices=ENGINES,
        help="Recogniser: zero-shot engine, checkpoint, pretrained SVTRv2 or TensorRT.",
    )
    p.add_argument("--rescore", action="store_true", help="Re-score saved predictions only")
    p.add_argument("--checkpoint", type=Path, help="train_ocr.py checkpoint")
    p.add_argument("--trt-engine", type=Path, help="export_ocr_trt.py engine (--engine trt)")
    p.add_argument("--name", help="Report name (default: the model display name)")
    p.add_argument(
        "--data",
        type=Path,
        default=Path("data/processed/ocr"),
        help="OCR dataset folder with manifest_ocr.csv and crops/.",
    )
    p.add_argument(
        "--split", default="test", choices=["train", "val", "test"], help="Split to score."
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path("reports/ocr_eval"),
        help="Report folder; one sub-folder per model plus summary.md.",
    )
    p.add_argument("--limit", type=int, default=None, help="Evaluate only the first N crops")
    p.add_argument(
        "--warmup", type=int, default=5, help="Untimed warm-up batches before latency is measured."
    )
    return p.parse_args()


def build_engine(name: str, checkpoint=None, trt_engine=None):
    """Instantiate a recogniser and describe the device it runs on."""
    if name == "trt":
        from anpr.recognition.trt_ocr import TrtRecognizer

        return TrtRecognizer(trt_engine), "GPU"
    if name in ("checkpoint", "svtrv2-pretrained"):
        from anpr.recognition.models import CheckpointRecognizer

        if name == "checkpoint":
            return CheckpointRecognizer(checkpoint), "GPU"
        return CheckpointRecognizer.openocr_pretrained(), "GPU"
    from anpr.recognition.engines import EasyOcrRecognizer, PaddleOcrRecognizer

    if name == "easyocr":
        return EasyOcrRecognizer(gpu=True), "GPU"
    return PaddleOcrRecognizer(detect=name == "paddle-det", use_gpu=False), "CPU"


def load_crops(data: Path, df: pd.DataFrame) -> list:
    """Load the fixed evaluation crop of every row."""
    return [
        eval_crop(cv2.imread(str(data / r["crop_path"])), crop_box(r))
        for r in df.to_dict("records")
    ]


def save_galleries(run_dir: Path, df: pd.DataFrame, crops: list) -> None:
    """Write one failure gallery per data source."""
    for source in df["source"].unique():
        mask = (df["source"] == source).to_numpy()
        part = df[mask].reset_index(drop=True)
        failure_gallery(
            part, [c for c, m in zip(crops, mask) if m], run_dir / f"failures_{source}.jpg"
        )


def rescore(out: Path, data: Path) -> None:
    """Re-score every saved ``predictions.csv`` with the current labels and post-processing.

    Ground-truth text is refreshed from ``manifest_ocr.csv`` (by ``crop_id``), so audited label
    corrections apply to every model alike; crops no longer in the dataset are dropped.
    """
    labels = pd.read_csv(data / "manifest_ocr.csv", keep_default_na=False, dtype={"text": str})
    labels = labels.set_index("crop_id")["text"]
    for pred_path in sorted(out.glob("*/predictions.csv")):
        df = pd.read_csv(pred_path, keep_default_na=False, dtype={"text": str, "pred": str})
        df = df[df["crop_id"].isin(labels.index)].reset_index(drop=True)
        df["text"] = df["crop_id"].map(labels)
        df = add_postprocessed(df)
        metrics_path = pred_path.with_name("metrics.json")
        meta = json.loads(metrics_path.read_text("utf-8"))
        name = meta.pop("model")
        meta.pop("results", None)
        run_dir = write_report(out, name, df, score_predictions(df), meta)
        save_galleries(run_dir, df, load_crops(data, df))
        print(f"re-scored {name}")
    print(f"summary -> {update_summary(out)}")


def main() -> None:  # noqa: D103 - CLI entry point documented in the module docstring
    args = parse_args()
    if args.rescore:
        rescore(args.out, args.data)
        return
    if args.engine is None:
        raise SystemExit("--engine is required unless --rescore is given")
    manifest = pd.read_csv(args.data / "manifest_ocr.csv", keep_default_na=False)
    df = manifest[manifest["split"] == args.split].reset_index(drop=True)
    if args.limit:
        df = df.head(args.limit)
    crops = load_crops(args.data, df)
    engine, device = build_engine(args.engine, args.checkpoint, args.trt_engine)
    if args.name:
        engine.name = args.name
    engine.recognize(crops[: args.warmup])

    readings, seconds = [], 0.0
    for crop in tqdm(crops, desc=engine.name):
        t0 = time.perf_counter()
        readings.extend(engine.recognize([crop]))
        seconds += time.perf_counter() - t0
    df["pred_raw"] = [r.text for r in readings]
    df["conf"] = [round(r.conf, 4) for r in readings]
    df["pred"] = [normalize_plate(r.text) for r in readings]
    df = add_postprocessed(df)
    results = score_predictions(df)

    meta = {
        "split": args.split,
        "checkpoint": str(args.checkpoint or args.trt_engine or ""),
        "crops": len(df),
        "ms_per_crop": 1000 * seconds / max(len(df), 1),
        "device": device,
    }
    if hasattr(engine, "benchmark"):
        cap = getattr(getattr(engine, "meta", None), "max_batch", 32)
        for b in sorted({min(8, cap), min(32, cap)}):
            meta[f"ms_per_crop_batch{b}"] = engine.benchmark(crops, b)
    run_dir = write_report(args.out, engine.name, df, results, meta)
    save_galleries(run_dir, df, crops)
    print(f"{engine.name}: {len(df)} crops, {meta['ms_per_crop']:.1f} ms/crop ({device})")
    for name, r in results.items():
        f, raw = r["format"], r["raw"]
        print(
            f"  {name:8s} n={f['n']:4d}  exact {100 * f['exact']:5.1f}% "
            f"(raw {100 * raw['exact']:5.1f}%)  CER {100 * f['cer']:5.1f}%"
        )
    print(f"summary -> {update_summary(args.out)}")


if __name__ == "__main__":
    main()
