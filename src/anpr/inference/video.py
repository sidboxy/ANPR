"""Run a detector over a video and write an annotated copy plus per-run statistics.

The detector only has to expose ``name`` and ``predict(image_bgr, conf)`` (see
:mod:`anpr.detection.trained`), so YOLO and RF-DETR go through the same loop.
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

from anpr.utils.viz import draw_predictions


@dataclass
class VideoRunStats:
    """Summary of one detector pass over a video."""

    model: str
    video: str
    output: str
    frames: int = 0
    input_size: List[int] = field(default_factory=list)
    output_size: List[int] = field(default_factory=list)
    fps_source: float = 0.0
    latency_ms_mean: float = 0.0
    latency_ms_p95: float = 0.0
    detections_per_frame: Dict[str, float] = field(default_factory=dict)
    frames_with_detection: Dict[str, float] = field(default_factory=dict)
    sample_frames: List[str] = field(default_factory=list)
    wall_fps: float = 0.0  # end-to-end throughput: decode + inference + drawing + encoding
    gpu_util_mean: Optional[float] = None
    pipeline: str = "sequential"
    stage_ms: Dict[str, float] = field(default_factory=dict)
    ocr: Dict[str, object] = field(default_factory=dict)  # tracked plate reads (GPU pipeline)

    def to_dict(self) -> dict:
        """Return a JSON-serialisable dict."""
        return asdict(self)


def output_size(width: int, height: int, max_width: Optional[int]) -> tuple:
    """Scale ``(width, height)`` down to ``max_width`` keeping aspect ratio and even sizes.

    Args:
        width: Source width in pixels.
        height: Source height in pixels.
        max_width: Maximum output width, or None/0 to keep the source size.

    Returns:
        ``(out_width, out_height)``; both even, as most video codecs require.
    """
    if not max_width or width <= max_width:
        return width - width % 2, height - height % 2
    scale = max_width / width
    out_w, out_h = int(round(width * scale)), int(round(height * scale))
    return out_w - out_w % 2, out_h - out_h % 2


def summarise_counts(
    per_frame: Sequence[Counter], class_names: Sequence[str]
) -> tuple[Dict[str, float], Dict[str, float]]:
    """Mean detections per frame and share of frames with >= 1 detection, per class.

    Args:
        per_frame: One ``Counter`` of class names per processed frame.
        class_names: Classes to report (missing classes report 0).

    Returns:
        ``(mean_per_frame, fraction_of_frames_with_detection)``.
    """
    n = max(len(per_frame), 1)
    means = {c: round(sum(f[c] for f in per_frame) / n, 3) for c in class_names}
    present = {c: round(sum(1 for f in per_frame if f[c] > 0) / n, 3) for c in class_names}
    return means, present


def _scale_prediction(p, sx: float, sy: float):
    """Return a copy of prediction ``p`` with its box scaled by ``(sx, sy)``."""
    b = p.box
    return replace(p, box=(b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy))


def run_video(
    detector,
    video_path: Path,
    out_path: Path,
    class_names: Sequence[str],
    conf: float = 0.4,
    max_width: Optional[int] = 1920,
    max_frames: Optional[int] = None,
    stride: int = 1,
    n_samples: int = 4,
    sample_dir: Optional[Path] = None,
) -> VideoRunStats:
    """Annotate every ``stride``-th frame of a video with the detector's predictions.

    Frames are resized to the output size *before* inference; the detectors resize again to
    their own input size, so this only saves time and does not change what the model sees.
    Detectors with ``full_resolution = True`` (the two-stage pipeline, which crops vehicles
    from the frame) get the source frame instead, and their boxes are scaled for drawing.

    Args:
        detector: Object with ``name`` and ``predict(image_bgr, conf)``.
        video_path: Input video.
        out_path: Output ``.mp4`` path (parent directories are created).
        class_names: Names indexed by class id.
        conf: Confidence threshold for drawn/counted predictions.
        max_width: Output (and inference input) width cap; None keeps the source size.
        max_frames: Stop after this many processed frames (None = whole video).
        stride: Process every ``stride``-th frame; output FPS is scaled accordingly.
        n_samples: Number of evenly spaced annotated frames saved as JPG.
        sample_dir: Folder for the sample JPGs (default: next to ``out_path``).

    Returns:
        Run statistics.

    Raises:
        FileNotFoundError: If the video cannot be opened.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    src_w, src_h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    planned = (total + stride - 1) // stride if total > 0 else 0
    if max_frames:
        planned = min(planned, max_frames) if planned else max_frames
    sample_at = set(np.linspace(0, max(planned - 1, 0), n_samples).astype(int).tolist())
    sample_dir = sample_dir or out_path.parent / f"{out_path.stem}_samples"

    out_w, out_h = output_size(src_w, src_h, max_width)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps / stride, (out_w, out_h)
    )
    stats = VideoRunStats(
        model=detector.name,
        video=str(video_path),
        output=str(out_path),
        input_size=[src_w, src_h],
        output_size=[out_w, out_h],
        fps_source=fps,
    )
    full_res = getattr(detector, "full_resolution", False)
    latencies: List[float] = []
    per_frame: List[Counter] = []
    index = processed = 0
    t_start = time.perf_counter()
    try:
        while max_frames is None or processed < max_frames:
            index += 1
            if (index - 1) % stride:  # skipped frames are decoded but not converted
                if not cap.grab():
                    break
                continue
            ok, frame = cap.read()
            if not ok:
                break
            resized = (out_w, out_h) != (src_w, src_h)
            small = (
                cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
                if resized
                else frame
            )
            t0 = time.perf_counter()
            preds = detector.predict(frame if full_res else small, conf=conf)
            latencies.append((time.perf_counter() - t0) * 1000)
            preds = [p for p in preds if p.score >= conf]
            if full_res and resized:
                preds = [_scale_prediction(p, out_w / src_w, out_h / src_h) for p in preds]
            frame = small
            per_frame.append(Counter(class_names[p.class_id] for p in preds))
            header = f"{detector.name} | {1000 / latencies[-1]:.0f} FPS | frame {index}"
            annotated = draw_predictions(frame, preds, class_names, header=header)
            writer.write(annotated)
            if processed in sample_at:
                sample_dir.mkdir(parents=True, exist_ok=True)
                sample = sample_dir / f"frame_{index:05d}.jpg"
                cv2.imwrite(str(sample), annotated)
                stats.sample_frames.append(str(sample))
            processed += 1
    finally:
        cap.release()
        writer.release()

    stats.frames = processed
    stats.wall_fps = round(processed / max(time.perf_counter() - t_start, 1e-9), 2)
    if latencies:
        warm = latencies[5:] or latencies  # first calls include CUDA/cuDNN warm-up
        stats.latency_ms_mean = round(float(np.mean(warm)), 2)
        stats.latency_ms_p95 = round(float(np.percentile(warm, 95)), 2)
    stats.detections_per_frame, stats.frames_with_detection = summarise_counts(
        per_frame, class_names
    )
    return stats


def update_summary(out_dir: Path, runs: Sequence[dict]) -> Path:
    """Merge runs into ``out_dir/summary.json`` (keyed by output file); write ``summary.md``.

    Args:
        out_dir: Results folder of one video.
        runs: :meth:`VideoRunStats.to_dict` results of the runs just made.

    Returns:
        Path of the Markdown summary.
    """
    import json

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "summary.json"
    previous = json.loads(path.read_text("utf-8")) if path.exists() else []
    new_outputs = {r["output"] for r in runs}
    merged = [r for r in previous if r["output"] not in new_outputs] + list(runs)
    path.write_text(json.dumps(merged, indent=2), encoding="utf-8")

    first = merged[0]
    lines = [
        "# Video inference",
        "",
        f"Video: `{first['video']}` ({first['input_size'][0]}x{first['input_size'][1]}, "
        f"{first['fps_source']:.0f} FPS). *Model ms*: detector call(s) per frame. *End-to-end "
        "FPS*: frames processed per wall-clock second including decode, drawing and encoding "
        "(blank for runs made before it was measured). *Plates read*: distinct plates after "
        "tracking cars and voting over every reading of a car (runs with OCR); *car tracks*: "
        "tracked cars.",
        "",
        "| model | pipeline | frames | model ms (mean) | model ms (p95) | end-to-end FPS | "
        "GPU util | cars / frame | plates / frame | frames with plate | plates read | "
        "car tracks | output |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in merged:
        d, f = r["detections_per_frame"], r["frames_with_detection"]
        fps = r.get("wall_fps") or ""
        util = r.get("gpu_util_mean")
        ocr = r.get("ocr") or {}
        lines.append(
            f"| {r['model']} | {r.get('pipeline', 'sequential')} | {r['frames']} | "
            f"{r['latency_ms_mean']} | {r['latency_ms_p95']} | {fps} | "
            f"{'' if util is None else f'{util:.0f}%'} | {d.get('car', 0)} | "
            f"{d.get('plate', 0)} | {f.get('plate', 0):.1%} | {ocr.get('plates', '')} | "
            f"{ocr.get('car_tracks', '')} | `{Path(r['output']).name}` |"
        )
    md = out_dir / "summary.md"
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md
