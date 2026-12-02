"""End-to-end ANPR benchmark on a video: per-vehicle plate accuracy against human ground truth.

Unit of evaluation: **one vehicle passage** (the standard ANPR "read rate"). A frame-level
metric would count a car seen for 300 frames 300 times; what matters to a user is whether
each car's plate was reported correctly.

Ground truth (built once from a reviewed pipeline run, then reused for every later run):

* ``gt_vehicles.csv``: ``vehicle_id, text, status`` with status ``plate`` (readable plate,
  ``text`` is the truth), ``partial`` (the plate is never fully visible), ``unreadable`` or
  ``no_vehicle`` (false car detection). Only ``plate`` vehicles are scored; reports on the
  others count against precision.
* ``gt_observations.csv``: ``vehicle_id, frame, x1, y1, x2, y2``: the car box in every frame
  of the reviewed run. A new run's car tracks are mapped to GT vehicles by box overlap on
  shared frames, so the ground truth does not depend on that run's track ids.

The reviewed run's track labels become vehicles in :func:`build_ground_truth`: tracks labelled
with the same plate are one vehicle (a track split by an occlusion).

Metrics (:func:`score_run`):

* **accuracy** (end-to-end read rate): readable vehicles with a correct reported plate /
  readable vehicles;
* **capture rate**: readable vehicles with at least one plate reading;
* **precision**: correct reports / all reports (wrong text, duplicates, reports on partial or
  false vehicles are errors);
* **CER** of each readable vehicle's main report;
* the same vehicles scored with a **single random frame**, the **most confident frame** and
  the **vote**, to show what multi-frame voting adds;
* **single-frame accuracy by plate width** in pixels (how small a plate can still be read);
* **tracking**: tracks per vehicle (fragmentation) and tracks covering two vehicles (switches).
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from anpr.recognition.metrics import edit_distance
from anpr.recognition.voting import PlateVoter
from anpr.tracking.iou_tracker import greedy_match, iou_matrix
from anpr.tracking.plate_tracker import merge_by_plate

#: Ground-truth statuses; only ``plate`` vehicles are scored.
STATUSES = ("plate", "partial", "unreadable", "no_vehicle")
#: Plate-width bins (source pixels) for the single-frame accuracy breakdown.
WIDTH_BINS = (0, 80, 120, 160, 200, 10_000)

BOX = ["x1", "y1", "x2", "y2"]


def load_run(jsonl: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Read a pipeline ``.jsonl`` into car and plate tables.

    Returns:
        ``cars`` (``frame, track, x1..y2, score``) and ``plates`` (``frame, track, x1..y2,
        score, text, conf``; ``text`` empty and ``conf`` 0 for runs without OCR).
    """
    cars, plates = [], []
    with Path(jsonl).open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            frame = row["frame"]
            for c in row["cars"]:
                cars.append((frame, int(c[5]) if len(c) > 5 else 0, *c[:5]))
            for p in row["plates"]:
                text, conf = (p[5], p[6]) if len(p) >= 8 else ("", 0.0)
                plates.append((frame, int(p[-1]) if len(p) in (6, 8) else 0, *p[:5], text, conf))
    cars_df = pd.DataFrame(cars, columns=["frame", "track", *BOX, "score"])
    plates_df = pd.DataFrame(plates, columns=["frame", "track", *BOX, "score", "text", "conf"])
    return cars_df, plates_df


def review_frames(car_rows: pd.DataFrame, plate_rows: pd.DataFrame, k: int = 6) -> List[int]:
    """Frames to show for one track: the most confident read, then frames spread over the track.

    Readings below 0.3 confidence are skipped when better ones exist (they are often false or
    cut-off plate boxes). Without plate readings: the frame where the car is largest plus two
    spread frames.
    """
    if len(plate_rows):
        good = plate_rows[plate_rows["conf"] >= 0.3]
        rows = good if len(good) else plate_rows
        picks = [int(rows.loc[rows["conf"].idxmax(), "frame"])]
        frames = np.sort(rows["frame"].unique())
    else:
        area = (car_rows["x2"] - car_rows["x1"]) * (car_rows["y2"] - car_rows["y1"])
        picks = [int(car_rows.loc[area.idxmax(), "frame"])]
        frames = np.sort(car_rows["frame"].unique())
        k = min(k, 3)
    for q in np.linspace(0, 1, k):
        picks.append(int(frames[int(round(q * (len(frames) - 1)))]))
    return list(dict.fromkeys(picks))[:k]


def build_ground_truth(
    labels: pd.DataFrame, cars: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, List[int]]:
    """Turn reviewed track labels into run-independent GT vehicles + car observations.

    Args:
        labels: ``track_id, text, status`` from the review page.
        cars: Car table of the reviewed run (:func:`load_run`).

    Returns:
        ``(vehicles, observations, unlabelled track ids)``.
    """
    from anpr.data.plate_text import normalize_plate

    bad = set(labels["status"]) - set(STATUSES)
    if bad:
        raise ValueError(f"unknown status values {sorted(bad)}; expected {STATUSES}")
    vehicle_of: Dict[int, str] = {}
    vehicles = []
    by_text: Dict[str, str] = {}
    for row in labels.sort_values("track_id").itertuples(index=False):
        text = normalize_plate(str(row.text)) if row.status == "plate" else ""
        if row.status == "plate" and not text:
            raise ValueError(f"track {row.track_id}: status 'plate' needs the plate text")
        if text and text in by_text:  # same plate: another piece of the same vehicle
            vehicle_of[int(row.track_id)] = by_text[text]
            continue
        vid = f"v{len(vehicles) + 1:03d}"
        vehicles.append({"vehicle_id": vid, "text": text, "status": row.status})
        vehicle_of[int(row.track_id)] = vid
        if text:
            by_text[text] = vid
    obs = cars[cars["track"].isin(vehicle_of)].copy()
    obs["vehicle_id"] = obs["track"].map(vehicle_of)
    obs = obs[["vehicle_id", "frame", *BOX]].sort_values(["vehicle_id", "frame"])
    veh = pd.DataFrame(vehicles, columns=["vehicle_id", "text", "status"])
    spans = obs.groupby("vehicle_id")["frame"].agg(["min", "max"])
    veh["first_frame"] = veh["vehicle_id"].map(spans["min"])
    veh["last_frame"] = veh["vehicle_id"].map(spans["max"])
    veh["tracks"] = veh["vehicle_id"].map(
        lambda v: " ".join(str(t) for t, u in sorted(vehicle_of.items()) if u == v)
    )
    unlabelled = sorted(set(cars["track"]) - set(vehicle_of) - {0})
    return veh, obs.reset_index(drop=True), unlabelled


def map_tracks(
    cars: pd.DataFrame,
    gt_obs: pd.DataFrame,
    min_iou: float = 0.5,
    min_frames: int = 3,
) -> Tuple[Dict[int, str], List[int]]:
    """Assign each car track of a run to the GT vehicle it overlaps most often.

    Per frame, run boxes and GT boxes are matched one-to-one (greedy IoU >= ``min_iou``); a
    track goes to the vehicle it matched most (at least ``min_frames`` frames).

    Returns:
        ``(track -> vehicle_id, switched tracks)``; a switched track matched a second vehicle
        on at least ``min_frames`` frames (an identity switch).
    """
    votes: Dict[int, Counter] = defaultdict(Counter)
    gt_by_frame = {f: g for f, g in gt_obs.groupby("frame")}
    for frame, run in cars.groupby("frame"):
        gt = gt_by_frame.get(frame)
        if gt is None:
            continue
        pairs = greedy_match(iou_matrix(run[BOX].to_numpy(), gt[BOX].to_numpy()), min_iou)
        for r, g in pairs:
            votes[int(run["track"].iloc[r])][gt["vehicle_id"].iloc[g]] += 1
    mapping, switched = {}, []
    for track, counter in votes.items():
        (vid, n), *rest = counter.most_common()
        if n >= min_frames:
            mapping[track] = vid
            if rest and rest[0][1] >= min_frames:
                switched.append(track)
    return mapping, sorted(switched)


def track_rows(cars: pd.DataFrame, plates: pd.DataFrame, region: Optional[str]) -> List[dict]:
    """Re-run the per-track vote offline (same rules as the pipeline) from a run's readings."""
    spans = cars.groupby("track")["frame"].agg(["min", "max", "count"])
    rows = []
    for track, reads in plates[(plates["track"] > 0) & (plates["conf"] > 0)].groupby("track"):
        voter = PlateVoter(region)
        for r in reads.itertuples(index=False):
            voter.add(r.text, r.conf, r.frame)
        vote = voter.result()
        if vote is None:
            continue
        first, last, n = spans.loc[track] if track in spans.index else (0, 0, 0)
        rows.append(
            {
                "track_id": int(track),
                "plate": vote.text,
                "valid_format": vote.valid,
                "support": vote.support,
                "reads": vote.reads,
                "share": vote.share,
                "best_read": vote.best_text,
                "best_conf": vote.best_conf,
                "best_frame": vote.best_frame,
                "first_frame": int(first),
                "last_frame": int(last),
                "car_frames": int(n),
            }
        )
    return rows


def _cer(pred: str, truth: str) -> float:
    return edit_distance(pred, truth) / max(len(truth), 1)


def score_run(
    cars: pd.DataFrame,
    plates: pd.DataFrame,
    gt_vehicles: pd.DataFrame,
    gt_obs: pd.DataFrame,
    region: Optional[str] = "GB",
    min_support: int = 2,
    valid_only: bool = False,
    seed: int = 0,
) -> Tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Score one run against the ground truth.

    Args:
        cars: Car table of the run (:func:`load_run`).
        plates: Plate table of the run (:func:`load_run`).
        gt_vehicles: GT vehicles (:func:`build_ground_truth`).
        gt_obs: GT car observations (:func:`build_ground_truth`).
        region: Plate format used for post-processing and voting (None = no format rules).
        min_support: Readings of the voted text needed to report a plate (as the pipeline).
        valid_only: Report only plates that fit the region's format.
        seed: Seed of the random single-frame baseline.

    Returns:
        ``(metrics, per-vehicle table, per-report table)``.
    """
    mapping, switched = map_tracks(cars, gt_obs)
    rows = track_rows(cars, plates, region)
    reports = merge_by_plate(rows, min_support)
    if valid_only:
        reports = [r for r in reports if r["valid_format"]]
    truth = gt_vehicles.set_index("vehicle_id")
    readable = truth[truth["status"] == "plate"]

    # -- reports -> vehicles ------------------------------------------------------------------
    report_rows, credited = [], set()
    for rep in sorted(reports, key=lambda r: -r["support"]):
        vids = Counter(mapping.get(int(t)) for t in rep["track_ids"].split())
        vid = vids.most_common(1)[0][0]
        status = truth.at[vid, "status"] if vid in truth.index else None
        if vid is None or status is None:
            outcome = "no_gt_vehicle"
        elif status != "plate":
            outcome = f"on_{status}_vehicle"
        elif rep["plate"] == truth.at[vid, "text"]:
            outcome = "duplicate" if vid in credited else "correct"
            credited.add(vid)
        else:
            outcome = "wrong_text"
        report_rows.append({**rep, "vehicle_id": vid, "outcome": outcome})
    reports_df = pd.DataFrame(report_rows)

    # -- per readable vehicle: vote vs best single read vs random single read ----------------
    rng = np.random.default_rng(seed)
    voter = PlateVoter(region)
    plates = plates.assign(vehicle_id=plates["track"].map(mapping))
    plates = plates[plates["conf"] > 0]
    plates = plates.assign(
        read=[voter.postprocess(t) for t in plates["text"]], width=plates["x2"] - plates["x1"]
    )
    track_by_vehicle = defaultdict(list)
    for t, v in mapping.items():
        track_by_vehicle[v].append(t)
    vehicle_rows = []
    for vid, gt in readable.iterrows():
        reads = plates[plates["vehicle_id"] == vid]
        mine = reports_df[reports_df["vehicle_id"] == vid] if len(reports_df) else reports_df
        main = mine.sort_values("support", ascending=False).iloc[0] if len(mine) else None
        best = reads.loc[reads["conf"].idxmax(), "read"] if len(reads) else ""
        rand = reads["read"].iloc[rng.integers(len(reads))] if len(reads) else ""
        vehicle_rows.append(
            {
                "vehicle_id": vid,
                "gt": gt["text"],
                "reported": "" if main is None else main["plate"],
                "correct": vid in credited,
                "cer": 1.0 if main is None else round(_cer(main["plate"], gt["text"]), 4),
                "best_read": best,
                "random_read": rand,
                "reads": len(reads),
                "read_exact": round(float((reads["read"] == gt["text"]).mean()), 4)
                if len(reads)
                else 0.0,
                "max_plate_width": round(float(reads["width"].max()), 1) if len(reads) else 0.0,
                "tracks": len(track_by_vehicle.get(vid, [])),
                "first_frame": gt["first_frame"],
            }
        )
    veh = pd.DataFrame(vehicle_rows)

    # -- single-frame accuracy by plate width -----------------------------------------------
    scored = plates[plates["vehicle_id"].isin(readable.index)]
    scored = scored.assign(ok=scored["read"] == scored["vehicle_id"].map(readable["text"]))
    bins = pd.cut(scored["width"], WIDTH_BINS, right=False)
    by_width = {
        f"{int(iv.left)}-{int(iv.right) if iv.right < 10_000 else 'max'}px": {
            "reads": int(len(g)),
            "exact": round(float(g["ok"].mean()), 4) if len(g) else None,
        }
        for iv, g in scored.groupby(bins, observed=False)
    }

    n = len(readable)
    n_rep = len(reports_df)
    outcomes = Counter(reports_df["outcome"]) if n_rep else Counter()
    metrics = {
        "region": region,
        "valid_only": valid_only,
        "vehicles": {s: int((truth["status"] == s).sum()) for s in STATUSES},
        "readable_vehicles": n,
        "accuracy": round(len(credited) / n, 4) if n else None,
        "capture_rate": round(float((veh["reads"] > 0).mean()), 4) if n else None,
        "precision": round(outcomes["correct"] / n_rep, 4) if n_rep else None,
        "mean_cer": round(float(veh["cer"].mean()), 4) if n else None,
        "reports": n_rep,
        "report_outcomes": dict(outcomes),
        "per_vehicle_method_accuracy": {
            "random_single_frame": round(float((veh["random_read"] == veh["gt"]).mean()), 4),
            "most_confident_frame": round(float((veh["best_read"] == veh["gt"]).mean()), 4),
            "vote": round(float(veh["correct"].mean()), 4),
        }
        if n
        else {},
        "single_frame_exact": round(float(scored["ok"].mean()), 4) if len(scored) else None,
        "single_frame_by_plate_width": by_width,
        "tracking": {
            "tracks_mapped": len(mapping),
            "tracks_per_readable_vehicle": round(float(veh["tracks"].mean()), 3) if n else None,
            "fragmented_vehicles": int((veh["tracks"] > 1).sum()) if n else 0,
            "id_switch_tracks": switched,
        },
    }
    return metrics, veh, reports_df


def write_benchmark(
    out_dir: Path,
    runs: Sequence[Tuple[str, dict, pd.DataFrame, pd.DataFrame]],
    header: str,
) -> Path:
    """Write per-variant tables and a Markdown summary comparing the variants."""
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Video ANPR benchmark",
        "",
        header,
        "",
        "Accuracy = readable vehicles whose plate was reported exactly right; precision = correct"
        " reports / all reports; capture = readable vehicles with at least one plate reading.",
        "",
        "| variant | readable vehicles | accuracy | capture | precision | reports | mean CER | "
        "single frame | most confident frame | vote |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]

    def pct(v):
        return "" if v is None else f"{100 * v:.1f}"

    for name, m, veh, reps in runs:
        slug = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        veh.to_csv(out_dir / f"{slug}_vehicles.csv", index=False)
        reps.to_csv(out_dir / f"{slug}_reports.csv", index=False)
        (out_dir / f"{slug}_metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
        meth = m["per_vehicle_method_accuracy"]
        lines.append(
            f"| {name} | {m['readable_vehicles']} | {pct(m['accuracy'])} | "
            f"{pct(m['capture_rate'])} | {pct(m['precision'])} | {m['reports']} | "
            f"{pct(m['mean_cer'])} | {pct(meth.get('random_single_frame'))} | "
            f"{pct(meth.get('most_confident_frame'))} | {pct(meth.get('vote'))} |"
        )
    main = runs[0][1]
    lines += [
        "",
        f"## Single-frame accuracy by plate width ({runs[0][0]})",
        "",
        "| plate width | reads | exact |",
        "|---|---|---|",
    ]
    for k, v in main["single_frame_by_plate_width"].items():
        lines.append(f"| {k} | {v['reads']} | {pct(v['exact'])} |")
    t = main["tracking"]
    lines += [
        "",
        "## Tracking",
        "",
        f"- tracks mapped to GT vehicles: {t['tracks_mapped']}",
        f"- tracks per readable vehicle: {t['tracks_per_readable_vehicle']} "
        f"({t['fragmented_vehicles']} vehicles split into several tracks)",
        f"- identity switches (a track covering two vehicles): {len(t['id_switch_tracks'])}",
        "",
        f"## Report outcomes ({runs[0][0]})",
        "",
    ]
    lines += [f"- {k}: {v}" for k, v in sorted(main["report_outcomes"].items())]
    md = out_dir / "summary.md"
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md
