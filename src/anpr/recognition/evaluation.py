"""OCR evaluation: per-source and per-slice scores, reports and a running summary table.

Predictions are scored twice:

* ``raw``: the normalised engine output.
* ``format``: after :func:`anpr.data.plate_text.extract_plate`, the post-processing step the
  deployed pipeline applies: format-aware character correction (e.g. Vietnamese ``516...`` ->
  ``51G...``) and extraction of a valid plate from surrounding text (dealer names, "TEMP").

Slices: every source separately, all sources combined, and "tall" crops (plate height / width
> 0.5: tilted or two-row plates), the hardest layout for a line recogniser.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Mapping, Sequence

import numpy as np
import pandas as pd

from anpr.data.plate_text import extract_plate
from anpr.recognition.metrics import edit_distance, score

#: Height / width above which a crop counts as tall (tilted or two-row plate).
TALL_ASPECT = 0.5


def add_postprocessed(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``pred_format`` (post-processed prediction) to a predictions table."""
    out = df.copy()
    out["pred_format"] = [extract_plate(p, r) for p, r in zip(out["pred"], out["region"])]
    return out


def slices(df: pd.DataFrame) -> Dict[str, pd.Series]:
    """Boolean masks of the evaluation slices of a predictions table."""
    aspect = (df["box_y2"] - df["box_y1"]) / (df["box_x2"] - df["box_x1"])
    masks = {"all": pd.Series(True, index=df.index)}
    for source in sorted(df["source"].unique()):
        masks[source] = df["source"] == source
    masks["tall"] = aspect > TALL_ASPECT
    return masks


def score_predictions(df: pd.DataFrame) -> Dict[str, Dict[str, dict]]:
    """Score ``pred`` and ``pred_format`` against ``text`` on every slice.

    Returns:
        ``{slice: {"raw": scores, "format": scores}}`` with :class:`RecognitionScores` fields.
    """
    results: Dict[str, Dict[str, dict]] = {}
    for name, mask in slices(df).items():
        part = df[mask]
        results[name] = {
            "raw": asdict(score(part["pred"].tolist(), part["text"].tolist())),
            "format": asdict(score(part["pred_format"].tolist(), part["text"].tolist())),
        }
        # Every plate weighs the same, however many times its car was photographed.
        hits = (part["pred_format"] == part["text"]).groupby(part["text"]).mean()
        results[name]["format"]["plate_avg_exact"] = float(hits.mean()) if len(hits) else 0.0
        results[name]["format"]["plates"] = int(len(hits))
    return results


def write_report(
    out_dir: Path,
    name: str,
    predictions: pd.DataFrame,
    results: Mapping[str, Mapping[str, dict]],
    meta: Mapping[str, object],
) -> Path:
    """Write ``predictions.csv`` and ``metrics.json`` for one model under ``out_dir/<slug>``."""
    slug = "".join(c if c.isalnum() else "_" for c in name.lower()).strip("_")
    run_dir = Path(out_dir) / slug
    run_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(run_dir / "predictions.csv", index=False)
    payload = {"model": name, **meta, "results": results}
    (run_dir / "metrics.json").write_text(json.dumps(payload, indent=2), "utf-8")
    return run_dir


def update_summary(out_dir: Path) -> Path:
    """Rebuild ``summary.md`` from every ``*/metrics.json`` under ``out_dir``."""
    rows = []
    for path in sorted(Path(out_dir).glob("*/metrics.json")):
        m = json.loads(path.read_text("utf-8"))
        r = m["results"]
        row = {"Model": m["model"], "Split": m.get("split", "")}
        for key in [k for k in ("np1", "carlong", "tall", "all") if k in r]:
            row[f"{key} exact"] = f"{100 * r[key]['format']['exact']:.1f}"
            if key == "carlong" and "plate_avg_exact" in r[key]["format"]:
                row["carlong plate-avg"] = f"{100 * r[key]['format']['plate_avg_exact']:.1f}"
            row[f"{key} CER"] = f"{100 * r[key]['format']['cer']:.1f}"
        row["all exact (raw)"] = f"{100 * r['all']['raw']['exact']:.1f}"
        row["ms/crop"] = f"{m.get('ms_per_crop', float('nan')):.1f}"
        row["Device"] = m.get("device", "")
        rows.append(row)
    table = pd.DataFrame(rows)
    lines = [
        "# OCR evaluation",
        "",
        "Exact = % of plates read completely right; CER = character error rate (%). Scores are "
        "after plate post-processing (format correction + plate extraction); *all exact (raw)* "
        "is before it. *tall*: crops "
        f"with height/width > {TALL_ASPECT} (tilted or two-row plates). *carlong plate-avg*: "
        "accuracy per plate averaged over plates (a car photographed 70 times counts once). "
        "Latency is per crop, "
        "batch 1, after warm-up.",
        "",
    ]
    if not table.empty:
        header = "| " + " | ".join(table.columns) + " |"
        lines += [header, "|" + "---|" * len(table.columns)]
        lines += [
            "| " + " | ".join(str(v) for v in r) + " |" for r in table.itertuples(index=False)
        ]
    out = Path(out_dir) / "summary.md"
    out.write_text("\n".join(lines) + "\n", "utf-8")
    return out


def failure_gallery(
    df: pd.DataFrame,
    crops: Sequence[np.ndarray],
    path: Path,
    n: int = 40,
    height: int = 48,
) -> Path:
    """Save a grid of the worst-read crops with ground truth and prediction underneath."""
    import cv2

    dist = [edit_distance(p, t) for p, t in zip(df["pred_format"], df["text"])]
    order = [i for i in np.argsort(dist)[::-1] if dist[i] > 0][:n]
    tiles: List[np.ndarray] = []
    for i in order:
        c = crops[i]
        w = max(1, round(c.shape[1] * height / c.shape[0]))
        tile = np.full((height + 34, 240, 3), 255, np.uint8)
        img = cv2.resize(c, (min(w, 240), height))
        tile[:height, : img.shape[1]] = img
        row = df.iloc[i]
        cv2.putText(tile, f"GT  {row['text']}", (2, height + 14), 0, 0.4, (0, 120, 0), 1)
        cv2.putText(tile, f"OCR {row['pred_format']}", (2, height + 29), 0, 0.4, (0, 0, 200), 1)
        tiles.append(tile)
    if not tiles:
        tiles = [np.full((height + 34, 240, 3), 255, np.uint8)]
    tiles += [np.full_like(tiles[0], 255)] * (-len(tiles) % 5)
    grid = np.vstack([np.hstack(tiles[i : i + 5]) for i in range(0, len(tiles), 5)])
    cv2.imwrite(str(path), grid)
    return Path(path)
