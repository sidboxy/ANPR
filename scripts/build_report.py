"""Build the design report in ``docs/report`` from the pipeline's own outputs.

The report page (``docs/report/index.html``) is written by hand; every number its charts and
tables show is collected here from the files the pipeline produced (manifests, summaries,
label files, evaluation reports) and embedded into the page as one JSON block. Images
(dataset samples, auto-label overlays, before/after views) are rendered into
``docs/report/assets``. Re-running the script after a pipeline change updates the report.

Example:
    python scripts/build_report.py              # all modules built so far
    python scripts/build_report.py --modules m1

Outputs:
    docs/report/index.html     JSON block between the report-data markers is replaced
    docs/report/assets/<m>/    rendered images per module
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd

from anpr.data import analysis as eda
from anpr.data.autolabel_pipeline import read_image
from anpr.data.voc import IMAGE_EXTENSIONS
from anpr.data.yolo_io import read_yolo_labels, yolo_to_xyxy

REPO = Path(__file__).resolve().parents[1]
DOCS = REPO / "docs" / "report"
PROCESSED = REPO / "data" / "processed"
RAW_NP1 = REPO / "data" / "raw" / "NP_1"

#: Box colours in BGR, matching the report palette: car = blue, plate = amber.
CAR_BGR = (224, 125, 37)
PLATE_BGR = (0, 166, 242)
DATA_START = '<script id="report-data" type="application/json">'
DATA_END = "</script><!-- /report-data -->"
SOURCES = ("State-wise_OLX", "google_images", "video_images")


# --------------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------------


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_jpg(path: Path, image: np.ndarray, quality: int = 82) -> str:
    """Write a JPEG (unicode-safe) and return its path relative to the report folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError(f"cannot encode {path}")
    buf.tofile(str(path))
    return path.relative_to(DOCS).as_posix()


def _fit_height(image: np.ndarray, height: int) -> np.ndarray:
    scale = height / image.shape[0]
    return cv2.resize(image, (max(1, round(image.shape[1] * scale)), height), cv2.INTER_AREA)


def _fit_width(image: np.ndarray, width: int) -> np.ndarray:
    if image.shape[1] <= width:
        return image
    scale = width / image.shape[1]
    return cv2.resize(image, (width, max(1, round(image.shape[0] * scale))), cv2.INTER_AREA)


def _draw_labels(image: np.ndarray, label_path: Path, names: Sequence[str]) -> np.ndarray:
    """Draw YOLO labels on a copy of ``image`` (car blue, plate amber)."""
    out = image.copy()
    h, w = out.shape[:2]
    thick = max(2, round(max(h, w) / 250))
    for row in read_yolo_labels(label_path):
        x1, y1, x2, y2 = yolo_to_xyxy(row)
        color = PLATE_BGR if names[row[0]] == "plate" else CAR_BGR
        cv2.rectangle(out, (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h)), color, thick)
    return out


def _crop_to(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Scale ``image`` to cover ``width`` x ``height`` and centre-crop (no distortion)."""
    scale = max(width / image.shape[1], height / image.shape[0])
    resized = cv2.resize(
        image,
        (max(width, round(image.shape[1] * scale)), max(height, round(image.shape[0] * scale))),
        interpolation=cv2.INTER_AREA,
    )
    y0 = (resized.shape[0] - height) // 2
    x0 = (resized.shape[1] - width) // 2
    return resized[y0 : y0 + height, x0 : x0 + width]


def _hist(values: Sequence[float], edges: Sequence[float]) -> List[dict]:
    counts, _ = np.histogram(np.clip(values, edges[0], edges[-1] - 1e-9), bins=edges)
    return [
        {"lo": float(lo), "hi": float(hi), "n": int(n)}
        for lo, hi, n in zip(edges[:-1], edges[1:], counts)
    ]


# --------------------------------------------------------------------------------------------
# M0: overview (headline numbers, each read from the report that owns it)
# --------------------------------------------------------------------------------------------

VIDEO = "Traffic-Flow-In-SnapYT.App"
VIDEO_RUN = f"{VIDEO}_pipeline_nvdec_2lane_graphs_ocr"


def collect_m0() -> dict:
    """Headline results; the owning module documents how each one is measured."""
    reports = REPO / "reports"
    detectors = pd.read_csv(reports / "model_eval_trt_preresize" / "summary.csv")
    trt = detectors[detectors["model"].str.contains("TensorRT")].iloc[0]
    ocr = _read_json(
        reports / "ocr_eval" / "svtrv2_t_fine_tuned__np_1_carlong__tensorrt_fp16" / "metrics.json"
    )
    video = _read_json(
        reports / "video_eval" / VIDEO / VIDEO_RUN / "vote_+_gb_format_rules_metrics.json"
    )
    runs = _read_json(REPO / "results" / VIDEO / "summary.json")

    def run(match: str) -> dict:
        found = [r for r in runs if Path(r["output"]).name == match]
        return found[-1] if found else {}

    sequential = run(f"{VIDEO}_2stage_self_rfdetr_small_tensorrt_fp16.mp4")
    pipeline = run(f"{VIDEO}_pipeline_nvdec_2lane_graphs.mp4")
    with_ocr = run(f"{VIDEO_RUN}.mp4")
    return {
        "detector": {
            "map": float(trt["AP50-95"]),
            "plate_map": float(trt["plate AP50-95"]),
            "plate_recall": float(trt["plate image recall @0.5"]),
            "latency_ms": float(trt["latency ms (mean)"]),
        },
        "ocr": {
            "exact": ocr["results"]["all"]["format"]["exact"],
            "cer": ocr["results"]["all"]["format"]["cer"],
            "crops": ocr["crops"],
            "ms_batch16": ocr["ms_per_crop_batch16"],
        },
        "video": {
            "accuracy": video["accuracy"],
            "precision": video["precision"],
            "readable": video["readable_vehicles"],
            "reports": video["reports"],
        },
        "fps": {
            "sequential": sequential.get("wall_fps"),
            "pipeline": pipeline.get("wall_fps"),
            "pipeline_ocr": with_ocr.get("wall_fps"),
            "gpu_util_ocr": with_ocr.get("gpu_util_mean"),
            "gpu_util_det": pipeline.get("gpu_util_mean"),
            "frames": with_ocr.get("frames"),
            "input_size": with_ocr.get("input_size"),
        },
    }


def assets_m0() -> dict:
    """M0 has no rendered images (its figures are inline SVG)."""
    return {}


# --------------------------------------------------------------------------------------------
# M1: detection data
# --------------------------------------------------------------------------------------------


def _raw_inventory() -> Dict[str, Dict[str, int]]:
    """XML and image files per NP_1 source folder."""
    out = {}
    for source in SOURCES:
        folder = RAW_NP1 / source
        files = [p for p in folder.rglob("*") if p.is_file()]
        out[source] = {
            "xml": sum(p.suffix.lower() == ".xml" for p in files),
            "images": sum(p.suffix.lower() in IMAGE_EXTENSIONS for p in files),
        }
    return out


def collect_m1() -> dict:
    """Collect every number the M1 (detection data) section shows."""
    master = PROCESSED / "np1"
    car = PROCESSED / "np1_car"
    clean = PROCESSED / "np1_car_clean"

    auto_summary = _read_json(master / "summary.json")
    auto_manifest = pd.read_csv(master / "manifest.csv", keep_default_na=False)
    reviewed = eda.load_manifest(master)
    decisions = _read_json(master / "review_decisions.json")
    subset = _read_json(car / "subset_summary.json")
    clean_summary = _read_json(clean / "clean_summary.json")

    final = eda.load_manifest(clean)
    names = eda.load_class_names(clean)
    objects = eda.load_objects(clean, final, class_names=names)
    plates = objects[objects["class"] == "plate"]
    cars = objects[objects["class"] == "car"]

    master_objects = eda.load_objects(master, reviewed)
    master_plates = master_objects[master_objects["class"] == "plate"]

    # Review: vehicles decided and the frames they cover.
    action_counts = Counter(
        f"{d['action']}_{d['owner_class']}" if d["action"] == "accept" else d["action"]
        for d in decisions.values()
    )

    # Splits: images, boxes, distinct plates; and the leakage check.
    split_rows = []
    for split in ("train", "val", "test"):
        m = final[final["split"] == split]
        o = objects[objects["split"] == split]
        split_rows.append(
            {
                "split": split,
                "images": int(len(m)),
                "cars": int((o["class"] == "car").sum()),
                "plates": int((o["class"] == "plate").sum()),
                "unique_plates": int(m.loc[m["plate_valid"], "plate_text"].nunique()),
                "by_source": {s: int((m["source"] == s).sum()) for s in SOURCES},
            }
        )
    valid = final[final["plate_valid"]]
    splits_per_plate = valid.groupby("plate_text")["split"].nunique()

    text = eda.plate_text_summary(final)
    per_plate = valid.groupby("plate_text").size()
    resolution = eda.resolution_table(final).reset_index()

    return {
        "raw": _raw_inventory(),
        "autolabel": {
            "images": auto_summary["n_images"],
            "tiers": auto_summary["tiers"],
            "tiers_by_source": auto_summary["tiers_by_source"],
            "reasons": auto_summary["review_reasons"],
            "owner_class": auto_summary["owner_class"],
            "issues": auto_summary["data_issues"],
            "tier_config": auto_summary["tier_config"],
            "fuse_iou": auto_summary["fuse_iou"],
            "detectors": [
                {k: d[k] for k in ("name", "conf", "iou", "imgsz")}
                for d in auto_summary["detectors"]
            ],
            "flagged_frames": int(auto_manifest["tier"].isin(["review", "reject"]).sum()),
            "owner_score": {
                tier: {
                    "p10": float(g.quantile(0.1)),
                    "p50": float(g.median()),
                    "p90": float(g.quantile(0.9)),
                }
                for tier, g in auto_manifest[auto_manifest["owner_class"] != ""].groupby("tier")[
                    "owner_score"
                ]
            },
        },
        "review": {
            "vehicles": len(decisions),
            "actions": dict(action_counts),
            "frames_reviewed": int(reviewed["reviewed"].astype(str).str.lower().eq("true").sum()),
            "tiers_after": reviewed["tier"].value_counts().to_dict(),
            "owner_after": reviewed["owner_class"].replace("", "none").value_counts().to_dict(),
        },
        "subset": {
            "images": int(sum(subset["images"].values())),
            "excluded": subset["excluded_owner_classes"],
            "kept_boxes": subset["kept_boxes"],
            "removed_other_class_boxes": subset["removed_boxes"],
        },
        "clean": {
            "config": clean_summary["config"],
            "images": clean_summary["images"],
            "images_changed": clean_summary["images_changed"],
            "boxes_removed": clean_summary["boxes_removed"],
            "boxes_painted": clean_summary["boxes_painted"],
            "duplicates": clean_summary["duplicate_boxes_removed"],
            "cars_before": int(subset["kept_boxes"].get("car", 0)),
            "cars_after": int(len(cars)),
        },
        "final": {
            "images": int(len(final)),
            "boxes": {"car": int(len(cars)), "plate": int(len(plates))},
            "splits": split_rows,
            "plates_in_several_splits": int((splits_per_plate > 1).sum()),
            "text": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in text.items()},
            "images_per_plate": {
                "1": int((per_plate == 1).sum()),
                "2": int((per_plate == 2).sum()),
                "3-5": int(per_plate.between(3, 5).sum()),
                "6-10": int(per_plate.between(6, 10).sum()),
                "11+": int((per_plate >= 11).sum()),
            },
            "most_repeated_plate": {
                "text": str(per_plate.idxmax()),
                "images": int(per_plate.max()),
            },
            "states": eda.state_distribution(final).head(15).to_dict(),
            "n_states": int(eda.state_distribution(final).size),
            "resolution": resolution.round(2).to_dict("records"),
            "plate_width_native": _hist(
                plates["w_px"], [0, 40, 60, 80, 100, 120, 140, 160, 200, 250, 300, 400, 2000]
            ),
            "plate_width_640": _hist(
                plates["w_px_640"], [0, 40, 60, 80, 100, 120, 140, 160, 200, 250, 300, 400, 700]
            ),
            "plate_w_native_p50": float(plates["w_px"].median()),
            "plate_w_640_p50": float(plates["w_px_640"].median()),
            "plate_below_80_native": float((plates["w_px"] < eda.OCR_MIN_PLATE_WIDTH).mean()),
            "plate_small_640": float((plates["size_bucket"] == "small").mean()),
            "plate_size_buckets": plates["size_bucket"].value_counts().to_dict(),
            "plate_aspect_p50": float(plates["aspect"].median()),
            "car_rel_area": _hist(
                cars["rel_area"], [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001]
            ),
            "car_rel_area_p50": float(cars["rel_area"].median()),
            "car_size_buckets": cars["size_bucket"].value_counts().to_dict(),
            "master_plate_below_80_native": float(
                (master_plates["w_px"] < eda.OCR_MIN_PLATE_WIDTH).mean()
            ),
            "invalid_examples": eda.invalid_plate_examples(final, 12)
            .reset_index()
            .to_dict("records"),
        },
    }


def _sample_gallery(rng: random.Random, per_source: int = 4) -> List[dict]:
    """Final training images with their labels drawn, a few per source."""
    clean = PROCESSED / "np1_car_clean"
    manifest = eda.load_manifest(clean)
    names = eda.load_class_names(clean)
    images = {p.stem: p for p in (clean / "images").iterdir()}
    items = []
    for source in SOURCES:
        ids = manifest.loc[manifest["source"] == source, "image_id"].tolist()
        for image_id in rng.sample(ids, per_source):
            image = read_image(images[image_id])
            drawn = _draw_labels(image, clean / "labels" / f"{image_id}.txt", names)
            row = manifest[manifest["image_id"] == image_id].iloc[0]
            rel = _write_jpg(
                DOCS / "assets" / "m1" / f"sample_{source}_{len(items)}.jpg",
                _fit_height(drawn, 300),
            )
            items.append(
                {
                    "src": rel,
                    "source": source,
                    "plate": row["plate_text_raw"],
                    "size": f"{row['width']}x{row['height']}",
                    "split": row["split"],
                }
            )
    return items


def _tier_examples() -> List[dict]:
    """One auto-label overlay per tier / review reason (as the reviewer saw them)."""
    master = PROCESSED / "np1"
    manifest = pd.read_csv(master / "manifest.csv", keep_default_na=False)
    wanted = [
        ("accept", "", "accept_sample"),
        ("review", "owner_class_disagreement", "review"),
        ("review", "owner_low_score", "review"),
        ("review", "unconfirmed_extra_vehicle", "review"),
        ("reject", "no_vehicle_detected", "reject"),
    ]
    items = []
    for tier, reason, folder in wanted:
        candidates = manifest[(manifest["tier"] == tier)]
        if reason:
            candidates = candidates[candidates["reasons"] == reason]
        for image_id in candidates["image_id"]:
            path = master / "review" / folder / f"{image_id}.jpg"
            if path.exists():
                image = read_image(path)
                rel = _write_jpg(
                    DOCS / "assets" / "m1" / f"tier_{tier}_{reason or 'ok'}.jpg",
                    _fit_height(image, 320),
                )
                items.append({"src": rel, "tier": tier, "reason": reason or "ok"})
                break
    return items


def _repeat_vehicle_sheet(plate: str, n: int = 8) -> dict:
    """Contact sheet of frames showing one vehicle (why splits must be grouped)."""
    master = PROCESSED / "np1"
    manifest = pd.read_csv(master / "manifest.csv", keep_default_na=False)
    rows = manifest[manifest["plate_text"] == plate].sort_values("image_id")
    step = max(1, len(rows) // n)
    images = {p.stem: p for p in (master / "images").iterdir()}
    tiles = [_crop_to(read_image(images[i]), 300, 200) for i in rows["image_id"].iloc[::step][:n]]
    width = 4 * 300
    canvas = np.full((2 * 200 + 8, width + 3 * 8, 3), 255, np.uint8)
    for k, tile in enumerate(tiles):
        r, c = divmod(k, 4)
        canvas[r * 208 : r * 208 + 200, c * 308 : c * 308 + 300] = tile
    rel = _write_jpg(DOCS / "assets" / "m1" / "repeat_vehicle.jpg", canvas)
    return {"src": rel, "plate": plate, "frames": int(len(rows))}


def _clean_before_after() -> List[str]:
    """Copy the cleaning previews (before | after) made by ``clean_car_dataset.py``."""
    out = []
    for path in sorted((PROCESSED / "np1_car_clean" / "preview").glob("before_after_*.jpg"))[:2]:
        out.append(
            _write_jpg(DOCS / "assets" / "m1" / path.name, _fit_width(read_image(path), 840))
        )
    return out


def _copy_figures(names: Sequence[str]) -> Dict[str, str]:
    src = REPO / "reports" / "data_analysis_car_clean" / "figures"
    dst = DOCS / "assets" / "m1"
    dst.mkdir(parents=True, exist_ok=True)
    out = {}
    for name in names:
        shutil.copyfile(src / name, dst / name)
        out[Path(name).stem] = (dst / name).relative_to(DOCS).as_posix()
    return out


def assets_m1(seed: int = 7) -> dict:
    """Render every image the M1 section shows."""
    rng = random.Random(seed)
    manifest = pd.read_csv(PROCESSED / "np1" / "manifest.csv", keep_default_na=False)
    repeated = manifest[manifest["plate_valid"]].groupby("plate_text").size().idxmax()
    return {
        "samples": _sample_gallery(rng),
        "tiers": _tier_examples(),
        "repeat": _repeat_vehicle_sheet(str(repeated)),
        "clean": _clean_before_after(),
        "figures": _copy_figures(["plate_heatmap.png", "car_heatmap.png"]),
    }


# --------------------------------------------------------------------------------------------
# M2 - M3: detector training, two-stage inference and evaluation
# --------------------------------------------------------------------------------------------

RESULTS = REPO / "results" / VIDEO
RUNS = REPO / "runs"


def _num(value) -> float | None:
    """Return ``value`` as a float, or None for blanks/NaN."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(out) else out


def _video_runs() -> List[dict]:
    """Every run in the video ``summary.json``, without the long sample-frame lists."""
    return [
        {k: v for k, v in run.items() if k not in ("sample_frames", "video")}
        for run in _read_json(RESULTS / "summary.json")
    ]


def _run_by_output(runs: Sequence[dict], suffix: str) -> dict:
    for run in runs:
        if Path(run["output"]).name == f"{VIDEO}_{suffix}.mp4":
            return run
    raise KeyError(suffix)


def collect_m2() -> dict:
    """Training curves and configs of both detectors, plus the whole-frame vs two-stage runs."""
    rf = pd.read_csv(RUNS / "rfdetr" / "small" / "metrics.csv")
    val = rf.dropna(subset=["val/mAP_50_95"]).groupby("epoch").last().reset_index()
    loss = rf.dropna(subset=["train/loss"]).groupby("epoch").last().reset_index()
    rf_curve = [
        {
            "epoch": int(r["epoch"]) + 1,
            "map": _num(r["val/mAP_50_95"]),
            "map50": _num(r["val/mAP_50"]),
            "ema_map": _num(r["val/ema_mAP_50_95"]),
        }
        for _, r in val.iterrows()
    ]
    rf_loss = [
        {"epoch": int(r["epoch"]) + 1, "loss": _num(r["train/loss"])} for _, r in loss.iterrows()
    ]
    cfg = _read_json(RUNS / "rfdetr" / "small" / "training_config.json")
    tc = cfg.get("train_config", {})
    mc = cfg.get("model_config", {})
    yolo = pd.read_csv(RUNS / "yolo" / "yolo11s" / "results.csv")
    yolo.columns = [c.strip() for c in yolo.columns]
    yolo_curve = [
        {
            "epoch": int(r["epoch"]),
            "map": _num(r["metrics/mAP50-95(B)"]),
            "map50": _num(r["metrics/mAP50(B)"]),
            "box_loss": _num(r["train/box_loss"]),
            "val_box_loss": _num(r["val/box_loss"]),
            "seconds": _num(r["time"]),
        }
        for _, r in yolo.iterrows()
    ]
    best_rf = max(rf_curve, key=lambda r: r["map"] or 0)
    best_yolo = max(yolo_curve, key=lambda r: r["map"] or 0)
    runs = _video_runs()
    video_rows = []
    for suffix, label, stage1, stage2 in (
        ("yolo11s", "YOLO11s, whole frame", "-", "-"),
        ("rfdetr_small", "RF-DETR-S, whole frame", "-", "-"),
        ("2stage_yolo11s", "COCO YOLO11s → fine-tuned YOLO11s", "COCO YOLO11s", "YOLO11s (ours)"),
        ("2stage_rfdetr_small", "COCO YOLO11s → RF-DETR-S", "COCO YOLO11s", "RF-DETR-S (ours)"),
        (
            "2stage_self_rfdetr_small",
            "RF-DETR-S → RF-DETR-S (chosen)",
            "RF-DETR-S (ours)",
            "RF-DETR-S (ours)",
        ),
    ):
        run = _run_by_output(runs, suffix)
        video_rows.append(
            {
                "label": label,
                "stage1": stage1,
                "stage2": stage2,
                "frames": run["frames"],
                "ms": run["latency_ms_mean"],
                "cars": run["detections_per_frame"].get("car"),
                "plates": run["detections_per_frame"].get("plate"),
                "frames_with_plate": run["frames_with_detection"].get("plate"),
            }
        )
    return {
        "rfdetr": {
            "curve": rf_curve,
            "loss": rf_loss,
            "epochs_run": len(rf_curve),
            "best": best_rf,
            "config": {
                k: tc.get(k)
                for k in (
                    "lr",
                    "lr_encoder",
                    "batch_size",
                    "grad_accum_steps",
                    "epochs",
                    "ema_decay",
                    "weight_decay",
                    "early_stopping_patience",
                    "multi_scale",
                    "expanded_scales",
                    "seed",
                )
            },
            "model": {
                k: mc.get(k)
                for k in (
                    "encoder",
                    "resolution",
                    "patch_size",
                    "projector_scale",
                    "dec_layers",
                    "hidden_dim",
                    "num_queries",
                    "group_detr",
                    "two_stage",
                )
            },
        },
        "yolo": {
            "curve": yolo_curve,
            "epochs_run": len(yolo_curve),
            "best": best_yolo,
            "hours": round((yolo_curve[-1]["seconds"] or 0) / 3600, 1),
        },
        "video": video_rows,
    }


def _copy_frame(src: Path, name: str, module: str, width: int = 960) -> str:
    return _write_jpg(DOCS / "assets" / module / name, _fit_width(read_image(src), width))


def assets_m2() -> dict:
    """Same moment of the test video under each inference design."""
    pick = {
        "whole_yolo": ("yolo11s", "frame_01440.jpg"),
        "whole_rfdetr": ("rfdetr_small", "frame_01440.jpg"),
        "two_stage_self": ("2stage_self_rfdetr_small", "frame_01439.jpg"),
        "two_stage_coco": ("2stage_rfdetr_small", "frame_01439.jpg"),
    }
    out = {}
    for key, (run, frame) in pick.items():
        src = RESULTS / f"{VIDEO}_{run}_samples" / frame
        if src.exists():
            out[key] = _copy_frame(src, f"{key}.jpg", "m2")
    curves = RUNS / "yolo" / "yolo11s" / "results.png"
    if curves.exists():
        out["yolo_results"] = _copy_frame(curves, "yolo_results.jpg", "m2", 1100)
    return out


def _eval_table(folder: str) -> dict:
    base = REPO / "reports" / folder
    summary = pd.read_csv(base / "summary.csv").to_dict(orient="records")
    per_class = pd.read_csv(base / "per_class.csv").to_dict(orient="records")
    return {"summary": summary, "per_class": per_class}


def collect_m3() -> dict:
    """Detector test-split metrics: PyTorch comparison, TensorRT parity, GPU preprocessing."""
    coco = _read_json(PROCESSED / "np1_car_coco" / "test" / "_annotations.coco.json")
    return {
        "test_images": len(coco["images"]),
        "test_boxes": len(coco["annotations"]),
        "pytorch": _eval_table("model_eval"),
        "tensorrt": _eval_table("model_eval_trt_preresize"),
        "direct": _eval_table("model_eval_trt_direct"),
    }


def assets_m3() -> dict:
    """Copy the YOLO training-run diagnostics (normalised confusion matrix, PR curve)."""
    out = {}
    for name in ("confusion_matrix_normalized.png", "BoxPR_curve.png"):
        src = RUNS / "yolo" / "yolo11s" / name
        if src.exists():
            out[Path(name).stem] = _copy_frame(src, Path(name).stem + ".jpg", "m3", 900)
    return out


# --------------------------------------------------------------------------------------------
# M4: GPU video pipeline
# --------------------------------------------------------------------------------------------


def collect_m4() -> dict:
    """Throughput of every video run (end-to-end FPS where measured, GPU use, stage times)."""
    runs = _video_runs()
    keep = []
    for suffix, label in (
        ("2stage_self_rfdetr_small", "PyTorch FP32, sequential"),
        ("2stage_self_rfdetr_small_tensorrt_fp16", "TensorRT FP16, sequential"),
        ("pipeline_nvdec_2lane_graphs", "GPU pipeline, detection only"),
        ("pipeline_nvdec_2lane_graphs_ocr", "GPU pipeline + OCR (final)"),
    ):
        run = _run_by_output(runs, suffix)
        keep.append(
            {
                "label": label,
                "frames": run["frames"],
                "model_ms": run["latency_ms_mean"],
                "model_ms_p95": run["latency_ms_p95"],
                "wall_fps": run.get("wall_fps"),
                "gpu_util": run.get("gpu_util_mean"),
                "stage_ms": run.get("stage_ms") or {},
                "pipeline": run.get("pipeline", "sequential"),
                "plates_per_frame": run["detections_per_frame"].get("plate"),
                "frames_with_plate": run["frames_with_detection"].get("plate"),
            }
        )
    return {
        "runs": keep,
        "video": {
            "size": runs[-1]["input_size"],
            "fps": runs[-1]["fps_source"],
            "frames": runs[-1]["frames"],
        },
    }


def assets_m4() -> dict:
    """M4 uses an inline diagram only."""
    return {}


# --------------------------------------------------------------------------------------------
# M5 - M8: OCR data, pseudo-labels, models, evaluation
# --------------------------------------------------------------------------------------------

OCR = PROCESSED / "ocr"


def collect_m5() -> dict:
    """OCR dataset: crops and plates per source/split, crop geometry, character balance, audit."""
    summary = _read_json(OCR / "ocr_dataset_summary.json")
    m = pd.read_csv(OCR / "manifest_ocr.csv", keep_default_na=False)
    raw = pd.read_csv(OCR / "manifest_crops.csv", keep_default_na=False)
    m["tall"] = m["plate_h"] / m["plate_w"].clip(lower=1) > 0.5
    geometry = {}
    for src, g in m.groupby("source"):
        geometry[src] = {
            "width_p50": float(g["plate_w"].median()),
            "height_p50": float(g["plate_h"].median()),
            "tall_share": float(g["tall"].mean()),
            "width_hist": _hist(
                g["plate_w"].to_numpy(), [0, 40, 60, 80, 100, 120, 160, 200, 300, 2000]
            ),
        }
    train = m[m["split"] == "train"]
    chars = Counter("".join(train["text"]))
    corrections = pd.read_csv(
        REPO / "data" / "review" / "label_corrections.csv", keep_default_na=False
    )
    return {
        "raw_crops": raw.groupby("source").size().to_dict(),
        "crops": summary["crops"],
        "unique_plates": summary["unique_plates"],
        "label_source": summary["label_source"],
        "review_outcomes": summary["review_outcomes"],
        "corrected_or_dropped": summary["crops_corrected_or_dropped"],
        "near_duplicates": summary["near_duplicate_texts_to_audit"],
        "np1_moved_to_test": summary["np1_texts_moved_to_test"],
        "leaks": summary["texts_in_test_and_train_or_val"],
        "off_format": summary["labels_not_matching_region_format"],
        "geometry": geometry,
        "chars_train": dict(sorted(chars.items())),
        "corrections": corrections.to_dict(orient="records"),
        "total_crops": int(len(m)),
    }


def _ocr_crop(row: pd.Series, height: int = 56) -> np.ndarray:
    image = read_image(OCR / row["crop_path"])
    x1, y1, x2, y2 = (int(row[k]) for k in ("box_x1", "box_y1", "box_x2", "box_y2"))
    pw, ph = x2 - x1, y2 - y1
    pad_x, pad_y = round(0.05 * pw), round(0.05 * ph)
    h, w = image.shape[:2]
    crop = image[max(0, y1 - pad_y) : min(h, y2 + pad_y), max(0, x1 - pad_x) : min(w, x2 + pad_x)]
    return _fit_height(crop, height)


def assets_m5(seed: int = 3) -> dict:
    """Test-split plate crops per source, as the recogniser sees them (tight box + 5%)."""
    m = pd.read_csv(OCR / "manifest_ocr.csv", keep_default_na=False)
    out = {}
    for src in ("np1", "carlong"):
        rows = m[(m["source"] == src) & (m["split"] == "test")].drop_duplicates("text")
        rows = rows.sample(n=min(8, len(rows)), random_state=seed)
        items = []
        for i, (_, row) in enumerate(rows.iterrows()):
            rel = _write_jpg(DOCS / "assets" / "m5" / f"crop_{src}_{i}.jpg", _ocr_crop(row), 90)
            items.append(
                {
                    "src": rel,
                    "text": row["text"],
                    "w": int(row["plate_w"]),
                    "h": int(row["plate_h"]),
                }
            )
        out[src] = items
    return out


def collect_m6() -> dict:
    """Pseudo-labelling outcome for CarLongPlate and the human review that followed."""
    p = pd.read_csv(OCR / "pseudo_labels.csv", keep_default_na=False)
    r = pd.read_csv(REPO / "data" / "review" / "ocr_review_labels.csv", keep_default_na=False)
    reasons = p.loc[p["status"] == "review", "reason"].value_counts().to_dict()
    accepted = p[p["status"] == "accepted"]
    return {
        "crops": int(len(p)),
        "status": p["status"].value_counts().to_dict(),
        "review_reasons": reasons,
        "accepted_support_p50": float(
            pd.to_numeric(accepted["support"], errors="coerce").median()
        ),
        "decisions": r["decision"].value_counts().to_dict(),
        "easyocr_agreement": float((p["easy_text"] != "").mean()) if "easy_text" in p else None,
    }


def _ocr_curve(run: str) -> List[dict]:
    m = pd.read_csv(RUNS / "ocr" / run / "metrics.csv")
    cols = [c for c in ("val_macro", "val_np1", "val_carlong", "loss") if c in m.columns]
    return [{"epoch": int(r["epoch"]), **{c: _num(r[c]) for c in cols}} for _, r in m.iterrows()]


def _log_params(run: str) -> float | None:
    log = RUNS / "ocr" / run / "train.log"
    if not log.exists():
        return None
    match = re.search(r"([\d.]+) M params", log.read_text(encoding="utf-8", errors="ignore"))
    return float(match.group(1)) if match else None


def collect_m7() -> dict:
    """Training curves and sizes of the trained recognisers."""
    runs = {
        "svtrv2_t": "SVTRv2-T fine-tuned (NP_1 + CarLong)",
        "svtrv2_t_np1_only": "SVTRv2-T fine-tuned (NP_1 only)",
        "crnn": "CRNN from scratch (NP_1 + CarLong)",
    }
    out = {}
    for run, label in runs.items():
        curve = _ocr_curve(run)
        best = max(curve, key=lambda r: r.get("val_macro") or 0)
        out[run] = {
            "label": label,
            "curve": curve,
            "best": best,
            "params_m": _log_params(run),
            "epochs": len(curve),
        }
    return {"runs": out}


def collect_m8() -> dict:
    """Every OCR model on the same test split, by source and slice."""
    rows = []
    for path in sorted((REPO / "reports" / "ocr_eval").glob("*/metrics.json")):
        d = _read_json(path)
        res = d["results"]
        rows.append(
            {
                "slug": path.parent.name,
                "model": d["model"],
                "device": d.get("device"),
                "ms": d.get("ms_per_crop"),
                "ms_b16": d.get("ms_per_crop_batch16"),
                "np1": res["np1"]["format"]["exact"],
                "np1_cer": res["np1"]["format"]["cer"],
                "carlong": res["carlong"]["format"]["exact"],
                "carlong_plate": res["carlong"]["format"].get("plate_avg_exact"),
                "tall": res["tall"]["format"]["exact"],
                "all": res["all"]["format"]["exact"],
                "all_raw": res["all"]["raw"]["exact"],
                "all_cer": res["all"]["format"]["cer"],
                "crops": d.get("crops"),
            }
        )
    rows.sort(key=lambda r: -r["all"])
    return {"models": rows}


def assets_m8() -> dict:
    """Copy the worst-read crop galleries of the chosen model and of PaddleOCR."""
    out = {}
    base = REPO / "reports" / "ocr_eval"
    for slug, name in (
        ("svtrv2_t_fine_tuned__np_1_carlong__tensorrt_fp16", "failures_np1.jpg"),
        ("paddleocr__det_rec", "failures_np1.jpg"),
    ):
        src = base / slug / name
        if src.exists():
            out[slug] = _copy_frame(src, f"{slug}_{name}", "m8", 1100)
    return out


# --------------------------------------------------------------------------------------------
# M9 - M11: OCR in the pipeline, tracking and voting, video benchmark
# --------------------------------------------------------------------------------------------

VIDEO_EVAL = REPO / "reports" / "video_eval" / VIDEO / VIDEO_RUN


def collect_m9() -> dict:
    """Cost of reading plates inside the pipeline."""
    trt = _read_json(
        REPO
        / "reports"
        / "ocr_eval"
        / "svtrv2_t_fine_tuned__np_1_carlong__tensorrt_fp16"
        / "metrics.json"
    )
    torch_run = _read_json(
        REPO / "reports" / "ocr_eval" / "svtrv2_t_fine_tuned__np_1_carlong" / "metrics.json"
    )
    runs = _video_runs()
    det = _run_by_output(runs, "pipeline_nvdec_2lane_graphs")
    ocr = _run_by_output(runs, "pipeline_nvdec_2lane_graphs_ocr")
    return {
        "latency": {
            "pytorch_b1": torch_run.get("ms_per_crop"),
            "trt_b1": trt.get("ms_per_crop"),
            "trt_b8": trt.get("ms_per_crop_batch8"),
            "trt_b16": trt.get("ms_per_crop_batch16"),
        },
        "parity": {
            "pytorch": torch_run["results"]["all"]["format"]["exact"],
            "trt": trt["results"]["all"]["format"]["exact"],
        },
        "det": {
            k: det.get(k) for k in ("wall_fps", "gpu_util_mean", "stage_ms", "latency_ms_mean")
        },
        "ocr": {
            k: ocr.get(k)
            for k in ("wall_fps", "gpu_util_mean", "stage_ms", "latency_ms_mean", "ocr")
        },
    }


def assets_m9() -> dict:
    """Frames of the final annotated output video (track id + voted plate per car)."""
    src = RESULTS / f"{VIDEO_RUN}_samples"
    out = {}
    for name in ("frame_01543.jpg", "frame_00515.jpg"):
        if (src / name).exists():
            out[Path(name).stem] = _copy_frame(src / name, f"final_{name}", "m9", 1280)
    return out


def collect_m10() -> dict:
    """Per-track and per-plate output of the final run."""
    plates = pd.read_csv(RESULTS / f"{VIDEO_RUN}_plates.csv", keep_default_na=False)
    tracks = pd.read_csv(RESULTS / f"{VIDEO_RUN}_tracks.csv", keep_default_na=False)
    return {
        "plates": plates.head(12).to_dict(orient="records"),
        "n_plates": int(len(plates)),
        "n_valid": int(plates["valid_format"].astype(str).str.lower().eq("true").sum()),
        "n_tracks": int(len(tracks)),
        "track_columns": list(tracks.columns),
    }


def collect_m11() -> dict:
    """Video benchmark: variants, reading methods, plate width, tracking, every wrong report."""
    variants = {}
    for path in sorted(VIDEO_EVAL.glob("*_metrics.json")):
        name = path.name.replace("_metrics.json", "")
        variants[name] = _read_json(path)
    main = "vote_+_gb_format_rules"
    vehicles = pd.read_csv(VIDEO_EVAL / f"{main}_vehicles.csv", keep_default_na=False)
    reports = pd.read_csv(VIDEO_EVAL / f"{main}_reports.csv", keep_default_na=False)
    wrong = vehicles[vehicles["correct"].astype(str).str.lower() != "true"]
    gt = pd.read_csv(
        REPO / "data" / "review" / "video_gt" / VIDEO / "gt_vehicles.csv", keep_default_na=False
    )
    return {
        "variants": variants,
        "main": main,
        "wrong_vehicles": wrong[
            ["vehicle_id", "gt", "reported", "cer", "reads", "read_exact", "max_plate_width"]
        ].to_dict(orient="records"),
        "false_reports": reports[reports["outcome"] != "correct"][
            ["plate", "valid_format", "support", "outcome"]
        ].to_dict(orient="records"),
        "gt_status": gt["status"].value_counts().to_dict(),
    }


# --------------------------------------------------------------------------------------------
# M12: code quality, tests and the code reference
# --------------------------------------------------------------------------------------------


def _signature(node: ast.AST) -> str:
    args = node.args  # type: ignore[attr-defined]
    names = [a.arg for a in args.posonlyargs + args.args if a.arg not in ("self", "cls")]
    if args.vararg:
        names.append("*" + args.vararg.arg)
    names += [a.arg for a in args.kwonlyargs]
    if args.kwarg:
        names.append("**" + args.kwarg.arg)
    return "(" + ", ".join(names) + ")"


def _first_paragraph(doc: str | None) -> str:
    return " ".join((doc or "").strip().split("\n\n")[0].split())


def _module_entry(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    members = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and not node.name.startswith("_"):
            entry = {
                "kind": "class" if isinstance(node, ast.ClassDef) else "def",
                "name": node.name,
                "sig": "" if isinstance(node, ast.ClassDef) else _signature(node),
                "doc": _first_paragraph(ast.get_docstring(node)),
            }
            if isinstance(node, ast.ClassDef):
                entry["methods"] = [
                    {
                        "name": m.name,
                        "sig": _signature(m),
                        "doc": _first_paragraph(ast.get_docstring(m)),
                    }
                    for m in node.body
                    if isinstance(m, ast.FunctionDef) and not m.name.startswith("_")
                ]
            members.append(entry)
    return {
        "path": path.relative_to(REPO).as_posix(),
        "lines": text.count("\n") + 1,
        "doc": _first_paragraph(ast.get_docstring(tree)),
        "members": members,
    }


def _test_counts() -> Dict[str, int]:
    counts = {}
    for path in sorted((REPO / "tests").glob("test_*.py")):
        counts[path.stem] = len(re.findall(r"^def test_", path.read_text(encoding="utf-8"), re.M))
    return counts


def _collected_tests() -> int | None:
    """Number of test cases pytest collects (parametrised cases counted)."""
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=600,
    )
    per_file = re.findall(r"^tests/\S+: (\d+)$", proc.stdout, re.M)  # "-q -q" style output
    if per_file:
        return sum(int(n) for n in per_file)
    match = re.search(r"(\d+) tests? collected", proc.stdout)
    return int(match.group(1)) if match else None


def collect_m12() -> dict:
    """Package and script reference (from docstrings), sizes and test inventory."""
    src = sorted(
        p
        for p in (REPO / "src" / "anpr").rglob("*.py")
        if "third_party" not in p.parts and p.name != "__init__.py"
    )
    scripts = sorted((REPO / "scripts").glob("*.py"))
    modules = [_module_entry(p) for p in src]
    script_entries = [_module_entry(p) for p in scripts]
    documented = sum(1 for m in modules + script_entries if m["doc"])
    public = [x for m in modules for x in m["members"]]
    return {
        "modules": modules,
        "scripts": script_entries,
        "tests": _test_counts(),
        "tests_collected": _collected_tests(),
        "lines_src": sum(m["lines"] for m in modules),
        "lines_scripts": sum(m["lines"] for m in script_entries),
        "module_docstrings": documented,
        "files": len(modules) + len(script_entries),
        "public_members": len(public),
        "public_documented": sum(1 for x in public if x["doc"]),
    }


def _no_assets() -> dict:
    return {}


# --------------------------------------------------------------------------------------------
# Page assembly
# --------------------------------------------------------------------------------------------

MODULES: Dict[str, Tuple[Callable[[], dict], Callable[[], dict]]] = {
    "m0": (collect_m0, assets_m0),
    "m1": (collect_m1, assets_m1),
    "m2": (collect_m2, assets_m2),
    "m3": (collect_m3, assets_m3),
    "m4": (collect_m4, assets_m4),
    "m5": (collect_m5, assets_m5),
    "m6": (collect_m6, _no_assets),
    "m7": (collect_m7, _no_assets),
    "m8": (collect_m8, assets_m8),
    "m9": (collect_m9, assets_m9),
    "m10": (collect_m10, _no_assets),
    "m11": (collect_m11, _no_assets),
    "m12": (collect_m12, _no_assets),
}


def inject_data(html_path: Path, data: dict) -> None:
    """Replace the JSON between the report-data markers of ``html_path``."""
    html = html_path.read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":"), default=str).replace("</", "<\\/")
    pattern = re.compile(re.escape(DATA_START) + ".*?" + re.escape(DATA_END), re.S)
    if not pattern.search(html):
        raise ValueError(f"report-data markers not found in {html_path}")
    html = pattern.sub(lambda _: DATA_START + payload + DATA_END, html)
    html_path.write_text(html, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--modules",
        nargs="+",
        default=list(MODULES),
        choices=list(MODULES),
        help="Report modules to (re)collect; the others keep their saved data.",
    )
    p.add_argument(
        "--page",
        type=Path,
        default=DOCS / "index.html",
        help="Report page whose report-data JSON block is replaced.",
    )
    return p.parse_args()


def main() -> None:
    """Collect data and assets for the chosen modules and embed them into the page."""
    args = parse_args()
    data_file = DOCS / "report_data.json"
    data = _read_json(data_file) if data_file.exists() else {}
    for name in args.modules:
        collect, assets = MODULES[name]
        data[name] = {"data": collect(), "assets": assets()}
        print(f"[{name}] collected")
    data_file.write_text(json.dumps(data, indent=1, default=str), encoding="utf-8")
    inject_data(args.page, data)
    print(f"wrote {data_file.relative_to(REPO)} and updated {args.page.relative_to(REPO)}")


if __name__ == "__main__":
    main()
