"""Score a pipeline run on a video against human ground truth (per-vehicle plate accuracy).

Step 1 (once per video, after labelling ``review.html`` from ``scripts/make_video_review.py``):

    python scripts/evaluate_video.py --build-gt

turns ``data/review/video_gt/<video>/video_gt_labels.csv`` + the reviewed run into
``gt_vehicles.csv`` and ``gt_observations.csv`` (independent of that run's track ids).

Step 2 (any run of the same video, e.g. after changing the tracker, the ROI or the model):

    python scripts/evaluate_video.py --run results/<video>/<run>.jsonl

Variants scored from the same run (the readings are re-voted offline): the pipeline as
configured (format rules of ``--region``), without format rules, and reporting only plates that
fit the format. Output: ``reports/video_eval/<video>/<run>/summary.md`` + per-vehicle and
per-report CSVs. See :mod:`anpr.evaluation.video_benchmark` for the metric definitions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from anpr.evaluation.video_benchmark import (
    build_ground_truth,
    load_run,
    score_run,
    write_benchmark,
)

DEFAULT_VIDEO = "Traffic-Flow-In-SnapYT.App"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--gt",
        type=Path,
        default=Path("data/review/video_gt") / DEFAULT_VIDEO,
        help="Ground-truth folder of the video (labels, gt_vehicles.csv, gt_observations.csv).",
    )
    p.add_argument("--build-gt", action="store_true", help="Build the GT from the labels first.")
    p.add_argument("--run", type=Path, default=None, help="Run .jsonl (default: reviewed run).")
    p.add_argument("--region", default="GB", help="Plate format (GB, IN, VN).")
    p.add_argument(
        "--min-support",
        type=int,
        default=2,
        help="Agreeing readings a track needs before its plate is reported.",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path("reports/video_eval"),
        help="Report folder; results go to <out>/<video>/<run>/.",
    )
    return p.parse_args()


def build(gt_dir: Path) -> Path:
    """Write ``gt_vehicles.csv`` / ``gt_observations.csv`` from the review labels."""
    meta = json.loads((gt_dir / "review_meta.json").read_text(encoding="utf-8"))
    labels = pd.read_csv(
        gt_dir / "video_gt_labels.csv", keep_default_na=False, dtype={"text": str}
    )
    cars, _ = load_run(Path(meta["run"]))
    vehicles, obs, unlabelled = build_ground_truth(labels, cars)
    vehicles.to_csv(gt_dir / "gt_vehicles.csv", index=False)
    obs.to_csv(gt_dir / "gt_observations.csv", index=False)
    counts = vehicles["status"].value_counts().to_dict()
    print(f"GT: {len(vehicles)} vehicles {counts} from {len(labels)} labelled tracks")
    if unlabelled:
        print(
            f"  note: {len(unlabelled)} short/unlabelled tracks not in the GT: {unlabelled[:20]}"
        )
    return Path(meta["run"])


def main() -> None:  # noqa: D103 - CLI entry point documented in the module docstring
    args = parse_args()
    reviewed_run = build(args.gt) if args.build_gt else None
    if args.run is None:
        meta = json.loads((args.gt / "review_meta.json").read_text(encoding="utf-8"))
        args.run = reviewed_run or Path(meta["run"])
    vehicles = pd.read_csv(args.gt / "gt_vehicles.csv", keep_default_na=False, dtype={"text": str})
    obs = pd.read_csv(args.gt / "gt_observations.csv")
    cars, plates = load_run(args.run)
    region = args.region.upper()
    variants = [
        (f"vote + {region} format rules", dict(region=region)),
        ("vote, no format rules", dict(region=None)),
        (
            f"vote + {region} rules, valid-format reports only",
            dict(region=region, valid_only=True),
        ),
    ]
    runs = []
    for name, kw in variants:
        m, veh, reps = score_run(cars, plates, vehicles, obs, min_support=args.min_support, **kw)
        runs.append((name, m, veh, reps))
    out = args.out / args.gt.name / args.run.stem
    header = f"Run: `{args.run}`. Ground truth: `{args.gt}` ({len(vehicles)} vehicles)."
    md = write_benchmark(out, runs, header)
    m = runs[0][1]
    print(
        f"{runs[0][0]}: accuracy {m['accuracy']:.1%} of {m['readable_vehicles']} readable "
        f"vehicles, precision {m['precision']:.1%}, capture {m['capture_rate']:.1%}"
    )
    print(f"summary -> {md}")


if __name__ == "__main__":
    main()
