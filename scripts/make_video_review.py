"""Build the ground-truth review page for a video from one pipeline run.

One card per tracked car: the car, and plate crops from several frames cut at the source
resolution (4K), so the plate can be read by eye. Plates are typed **blind** (the model's
reading is revealed only after saving), so the ground truth is not anchored on the model.

Example:
    python scripts/make_video_review.py --run results/<video>/<video>_pipeline_..._ocr.jsonl

Then open ``data/review/video_gt/<video>/review.html``, label every card, press *Download*
and save ``video_gt_labels.csv`` into that folder; ``scripts/evaluate_video.py --build-gt``
turns it into the reusable ground truth.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from anpr.evaluation.video_benchmark import load_run, review_frames, track_rows
from anpr.recognition.crops import pad_box

TEMPLATE = Path(__file__).with_name("video_review_template.html")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--run", type=Path, required=True, help="Pipeline .jsonl (with track ids)")
    p.add_argument(
        "--video",
        type=Path,
        default=Path("data/raw/videos/Traffic-Flow-In-SnapYT.App.mp4"),
        help="Source video, read at full resolution for the plate crops.",
    )
    p.add_argument("--out", type=Path, default=None, help="Default: data/review/video_gt/<video>")
    p.add_argument("--region", default="GB", help="Plate format of the model's vote (display).")
    p.add_argument("--crops", type=int, default=6, help="Plate crops per car.")
    p.add_argument("--min-car-frames", type=int, default=5, help="Skip shorter car tracks.")
    return p.parse_args()


def fit_height(img: np.ndarray, height: int) -> np.ndarray:
    """Resize to ``height`` keeping the aspect ratio (bicubic when enlarging)."""
    h, w = img.shape[:2]
    interp = cv2.INTER_CUBIC if height > h else cv2.INTER_AREA
    return cv2.resize(img, (max(1, round(w * height / h)), height), interpolation=interp)


def fit_width(img: np.ndarray, width: int) -> np.ndarray:
    """Shrink to at most ``width`` keeping the aspect ratio."""
    h, w = img.shape[:2]
    if w <= width:
        return img
    return cv2.resize(img, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA)


def main() -> None:  # noqa: D103 - CLI entry point documented in the module docstring
    args = parse_args()
    out = args.out or Path("data/review/video_gt") / args.video.stem
    (out / "crops").mkdir(parents=True, exist_ok=True)
    cars, plates = load_run(args.run)
    counts = cars.groupby("track").size()
    tracks = sorted(t for t, n in counts.items() if t > 0 and n >= args.min_car_frames)
    votes = {r["track_id"]: r for r in track_rows(cars, plates, args.region)}

    # Which crops to cut from which frame.
    jobs: dict = {}
    cards = []
    for t in tracks:
        c, p = cars[cars["track"] == t], plates[plates["track"] == t]
        frames = review_frames(c, p, args.crops)
        has_plate = len(p) > 0
        card = {
            "track": int(t),
            "first": int(c["frame"].min()),
            "last": int(c["frame"].max()),
            "car_frames": int(len(c)),
            "reads": int((p["conf"] > 0).sum()),
            "model": votes.get(t, {}).get("plate", ""),
            "model_support": votes.get(t, {}).get("support", 0),
            "car": f"crops/t{t:04d}_car.jpg",
            "plates": [],
        }
        car_frame = frames[0]
        jobs.setdefault(car_frame, []).append(("car", t, card["car"], None))
        for f in frames if has_plate else frames[1:]:
            path = f"crops/t{t:04d}_f{f:05d}.jpg"
            kind = "plate" if has_plate else "carbig"
            if has_plate and p[p["frame"] == f].empty:
                continue
            jobs.setdefault(f, []).append((kind, t, path, f))
            card["plates"].append({"src": path, "frame": int(f)})
        cards.append(card)

    by_frame_car = {(r.frame, r.track): r for r in cars.itertuples(index=False)}
    by_frame_plate = {(r.frame, r.track): r for r in plates.itertuples(index=False)}
    cap = cv2.VideoCapture(str(args.video))
    last = max(jobs) if jobs else -1
    for index in tqdm(range(last + 1), desc="cutting crops"):
        if index not in jobs:
            if not cap.grab():
                break
            continue
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        for kind, t, path, _ in jobs[index]:
            if kind == "plate":
                r = by_frame_plate[(index, t)]
                x1, y1, x2, y2 = pad_box((r.x1, r.y1, r.x2, r.y2), 0.3, w, h)
                img = fit_height(frame[y1:y2, x1:x2], 96)
            else:
                r = by_frame_car[(index, t)]
                x1, y1, x2, y2 = pad_box((r.x1, r.y1, r.x2, r.y2), 0.03, w, h)
                img = fit_width(frame[y1:y2, x1:x2], 360 if kind == "car" else 900)
            cv2.imwrite(str(out / path), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    cap.release()

    meta = {"run": str(args.run), "video": str(args.video), "region": args.region}
    (out / "review_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    html = TEMPLATE.read_text(encoding="utf-8")
    html = html.replace("/*DATA*/null", json.dumps({"meta": meta, "cards": cards}))
    html = html.replace("__STORAGE_KEY__", f"videoGt_{args.video.stem}")
    (out / "review.html").write_text(html, encoding="utf-8")
    print(f"{len(cards)} car tracks -> {out / 'review.html'}")


if __name__ == "__main__":
    main()
