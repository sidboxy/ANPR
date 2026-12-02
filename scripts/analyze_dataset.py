"""Generate the data-analysis report (tables, figures, markdown) for a processed dataset.

Example:
    python scripts/analyze_dataset.py --data data/processed/np1 --out reports/data_analysis

Outputs:
    <out>/data_analysis.md   report with every table and figure
    <out>/tables/*.csv       raw tables
    <out>/figures/*.png      figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import pandas as pd

from anpr.data import analysis as eda
from anpr.utils import plots
from anpr.utils.report import df_to_markdown, pct


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--data",
        type=Path,
        default=Path("data/processed/np1"),
        help="Processed dataset folder (images/, labels/, manifest).",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path("reports/data_analysis"),
        help="Report folder for data_analysis.md, tables/ and figures/.",
    )
    p.add_argument("--title", default="NP_1 (cars + Indian plates)", help="Report title suffix.")
    return p.parse_args()


def _no_totals(table: pd.DataFrame) -> pd.DataFrame:
    return table.drop(index="total", columns="total", errors="ignore")


def _subset_section(summary: dict) -> List[str]:
    """Markdown describing how a class subset was derived from the master dataset."""

    def fmt(counts: dict) -> str:
        return ", ".join(f"{k} {v:,}" for k, v in counts.items()) or "none"

    master_total = summary["master_backlog"].get("total", {})
    truck = summary["master_backlog"].get("truck", {})
    return [
        "## 0. How this subset was built",
        "",
        f"- Derived from the master dataset (`{summary['master_manifest']}`, "
        f"{summary['reviewed_frames']:,} frames reviewed so far).",
        "- An image is included when the vehicle that **owns the annotated plate is a car**.",
        f"- Images per tier: {fmt(summary['images'])}.",
        f"- Master images left out (plate owner): {fmt(summary['excluded_owner_classes'])}.",
        f"- Boxes kept: {fmt(summary['kept_boxes'])}.",
        f"- Background boxes of other classes removed from kept images: "
        f'{fmt(summary["removed_boxes"])}. Some of these "trucks" are SUVs, so they are now '
        "unlabelled cars; reviewing re-labels them.",
        f"- Master backlog: {master_total.get('total_vehicles', 0)} vehicles; of these, "
        f"{truck.get('total_vehicles', 0)} vehicles suggested as *truck* are worth checking "
        "because COCO models call many Indian SUVs trucks. Re-labelled as car, they join "
        "this subset.",
        "",
    ]


def _clean_section(summary: dict) -> List[str]:
    """Markdown describing the small-background-vehicle cleaning step."""
    cfg = summary["config"]
    inside = (
        "including boxes inside the main car's box"
        if cfg["max_inside_for_mask"] >= 1
        else f"except boxes more than {cfg['max_inside_for_mask']:.0%} inside the main box"
    )
    return [
        "## 0b. Cleaning of small background vehicles",
        "",
        f"- Rule: secondary vehicle boxes smaller than {cfg['min_area_ratio']:.2f} of the main "
        f"(plate-owning) car are removed ({cfg['mode']} mode), {inside}.",
        "- In mask mode the removed box is painted grey outside the main car's box and plate, "
        "so no unlabelled car pixels remain there.",
        f"- {summary['boxes_removed']:,} boxes removed in {summary['images_changed']:,} of "
        f"{summary['images']:,} images; {summary['boxes_painted']:,} painted; "
        f"{summary['small_boxes_kept_inside_main']:,} small boxes kept.",
        f"- Duplicate boxes of the same vehicle (IoU >= {cfg.get('dup_iou', 0.7):.2f}) removed: "
        f"{summary.get('duplicate_boxes_removed', 0):,} in "
        f"{summary.get('images_with_duplicates', 0):,} images.",
        "",
    ]


def main() -> None:  # noqa: D103 - CLI entry point documented in the module docstring
    args = parse_args()
    out, fig_dir, tab_dir = args.out, args.out / "figures", args.out / "tables"
    for d in (fig_dir, tab_dir):
        d.mkdir(parents=True, exist_ok=True)
    plots.apply_style()

    manifest = eda.load_manifest(args.data)
    class_names = eda.load_class_names(args.data)
    objects = eda.load_objects(args.data, manifest, class_names=class_names)
    subset_path = args.data / "subset_summary.json"
    subset = json.loads(subset_path.read_text("utf-8")) if subset_path.exists() else None
    clean_path = args.data / "clean_summary.json"
    clean = json.loads(clean_path.read_text("utf-8")) if clean_path.exists() else None
    tables = {
        "inventory_source_tier": eda.crosstab(manifest, "source", "tier"),
        "inventory_split_tier": eda.crosstab(manifest, "split", "tier"),
        "objects_class_tier": eda.class_table(objects, "tier"),
        "images_with_class_tier": eda.images_with_class(objects, "tier"),
        "objects_class_source": eda.class_table(objects, "source"),
        "owner_class_tier": eda.owner_class_table(manifest, "tier"),
        "owner_class_source": eda.owner_class_table(manifest, "source"),
        "review_reasons_owner": eda.reasons_table(manifest),
        "box_stats": eda.box_stats(objects),
        "size_buckets_640": eda.size_bucket_table(objects),
        "resolution_source": eda.resolution_table(manifest),
        "owner_score_tier": eda.owner_score_summary(manifest),
        "split_balance": eda.split_balance(objects, manifest),
        "invalid_plates": eda.invalid_plate_examples(manifest),
        "review_backlog": eda.review_backlog(manifest),
    }
    series = {
        "vehicles_per_image": eda.vehicles_per_image(objects, manifest),
        "images_per_plate": eda.images_per_plate(manifest),
        "states": eda.state_distribution(manifest),
        "char_frequency": eda.char_frequency(manifest),
    }
    for name, t in tables.items():
        t.to_csv(tab_dir / f"{name}.csv")
    for name, s in series.items():
        s.to_csv(tab_dir / f"{name}.csv", header=["count"])
    text = eda.plate_text_summary(manifest)
    kf = eda.key_findings(manifest, objects)

    # ---- figures ------------------------------------------------------------------------
    figs = {
        "tier_by_source": plots.stacked_barh(
            _no_totals(tables["inventory_source_tier"]),
            plots.TIER_COLORS,
            "Auto-label tier by source",
            "share of images (%)",
            fig_dir / "tier_by_source.png",
            normalize=True,
        ),
        "class_by_tier": plots.stacked_barh(
            _no_totals(tables["objects_class_tier"]),
            plots.TIER_COLORS,
            "Labelled boxes per class, by tier",
            "boxes",
            fig_dir / "class_by_tier.png",
        ),
        "owner_by_tier": plots.stacked_barh(
            _no_totals(tables["owner_class_tier"]).T,
            plots.CLASS_COLORS,
            "Plate-owner vehicle class within each tier",
            "share of images (%)",
            fig_dir / "owner_by_tier.png",
            normalize=True,
        ),
        "rel_area_by_class": plots.boxplot_by_class(
            objects,
            "rel_area",
            "Box area relative to image, per class",
            "box area / image area (log)",
            fig_dir / "rel_area_by_class.png",
        ),
        "plate_width": plots.hist_by_group(
            {
                "native": objects.loc[objects["class"] == "plate", "w_px"],
                "at 640 input": objects.loc[objects["class"] == "plate", "w_px_640"],
            },
            {"native": "#257de0", "at 640 input": "#f47230"},
            "Plate width in pixels",
            "plate width (px, log)",
            fig_dir / "plate_width.png",
            log_x=True,
            vline=eda.OCR_MIN_PLATE_WIDTH,
            vline_label=f"OCR heuristic {eda.OCR_MIN_PLATE_WIDTH}px",
        ),
        "owner_score": plots.hist_by_group(
            {
                t: manifest.loc[
                    (manifest["tier"] == t) & (manifest["owner_class"] != ""), "owner_score"
                ]
                for t in ("accept", "review")
            },
            plots.TIER_COLORS,
            "Fused plate-owner confidence by tier",
            "fused score",
            fig_dir / "owner_score.png",
            bins=30,
        ),
        "plate_heatmap": plots.position_heatmap(
            objects, "plate", "Where plates appear", fig_dir / "plate_heatmap.png"
        ),
        "vehicle_heatmap": plots.position_heatmap(
            objects, "car", "Where cars appear (box centres)", fig_dir / "car_heatmap.png"
        ),
        "images_per_plate": plots.bar_series(
            series["images_per_plate"],
            "#257de0",
            "Images per distinct plate (duplication)",
            "images showing the same plate",
            "distinct plates",
            fig_dir / "images_per_plate.png",
        ),
        "vehicles_per_image": plots.bar_series(
            series["vehicles_per_image"],
            "#257de0",
            "Vehicle boxes per image",
            "vehicles in image",
            "images",
            fig_dir / "vehicles_per_image.png",
        ),
        "states": plots.bar_series(
            series["states"].head(20),
            "#257de0",
            "Distinct plates per state (top 20)",
            "state code",
            "distinct plates",
            fig_dir / "states.png",
            label_bars=False,
        ),
        "chars": plots.bar_series(
            series["char_frequency"],
            "#257de0",
            "Character frequency in distinct valid plates (OCR class balance)",
            "character",
            "occurrences",
            fig_dir / "char_frequency.png",
            label_bars=False,
        ),
    }

    # ---- report -------------------------------------------------------------------------
    backlog = tables["review_backlog"]
    vehicle_objects = objects[objects["class"] != "plate"]
    shares = vehicle_objects["size_bucket"].value_counts(normalize=True)
    vehicle_sizes = ", ".join(
        f"{b} {pct(float(shares.get(b, 0.0)))}" for b in ("small", "medium", "large")
    )
    has_total = "total" in backlog.index
    backlog_vehicles = int(backlog.at["total", "total_vehicles"]) if has_total else 0
    backlog_frames = int(backlog.at["total", "total_frames"]) if has_total else 0
    subset_md = (_subset_section(subset) if subset else []) + (
        _clean_section(clean) if clean else []
    )

    def img(name: str) -> str:
        return f"![{name}](figures/{Path(figs[name]).name})"

    md: List[str] = [
        f"# Data analysis: {args.title}",
        "",
        f"Generated by `scripts/analyze_dataset.py` from `{manifest.attrs['source_file']}` "
        f"and `labels/`. Vehicle boxes are **auto-labels** (YOLO11x + RT-DETR-x ensemble); "
        f"plate boxes and plate text are the original human annotations.",
        "",
        "## Key numbers",
        "",
        f"- **{kf['images']:,} images**, {len(objects):,} boxes; "
        f"**{pct(kf['accept_rate'])}** accepted (automatically or in human review).",
        (
            f"- Cars are **{pct(kf['car_share_of_vehicles'])}** of vehicle boxes: the dataset "
            "is car-centric; two-wheelers, buses and trucks are incidental."
            if len(class_names) > 2
            else f"- Single vehicle class: {class_names[0]} (plus plate)."
        ),
        f"- Plate size: median width **{kf['plate_w_640_p50']:.0f} px at 640 input**; "
        f"**{pct(kf['plates_small_at_640'])}** are COCO-*small* (<32x32 px) at 640.",
        f"- **{pct(kf['plates_below_ocr_width'])}** of plates are narrower than "
        f"{eda.OCR_MIN_PLATE_WIDTH} px even at native resolution (hard for OCR).",
        f"- {text['unique_valid_plates']:,} distinct valid plates over {text['images']:,} images "
        f"(mean {text['images_per_plate_mean']:.2f} images/plate, max "
        f"{text['images_per_plate_max']}): grouped splitting is required.",
        f"- {pct(text['valid_rate'])} of transcriptions match an Indian plate format.",
        f"- Classes in the label files: {', '.join(class_names)}.",
        f"- Vehicle box sizes at 640 input: {vehicle_sizes}. A detector trained only on large "
        "vehicles needs scale augmentation to find distant ones.",
        f"- **Still awaiting human review: {backlog_vehicles:,} vehicles "
        f"({backlog_frames:,} frames, {pct(backlog_frames / max(len(manifest), 1))} of images).**",
        "",
        *subset_md,
        "## 1. Inventory and auto-label tiers",
        "",
        "Tier meaning: **accept** = both models agree, owner score >= 0.5 and the plate lies in "
        "the vehicle; **review** = usable but uncertain; **reject** = no vehicle found.",
        "",
        df_to_markdown(tables["inventory_source_tier"]),
        "",
        img("tier_by_source"),
        "",
        df_to_markdown(tables["inventory_split_tier"]),
        "",
        "## 2. Classes: what is accepted vs. what is in review",
        "",
        "### 2.1 All labelled boxes per class and tier",
        "",
        "Includes background vehicles, not only the plate owner.",
        "",
        df_to_markdown(tables["objects_class_tier"]),
        "",
        img("class_by_tier"),
        "",
        "### 2.2 Images containing each class",
        "",
        df_to_markdown(tables["images_with_class_tier"]),
        "",
        "### 2.3 Plate-owner vehicle class (the vehicle the plate belongs to)",
        "",
        df_to_markdown(tables["owner_class_tier"]),
        "",
        img("owner_by_tier"),
        "",
        "### 2.4 Why images were sent to review",
        "",
        "Reasons per plate-owner class (an image can have several reasons).",
        "",
        df_to_markdown(tables["review_reasons_owner"]),
        "",
        df_to_markdown(tables["owner_score_tier"], 2),
        "",
        img("owner_score"),
        "",
        "### 2.5 Classes per source",
        "",
        df_to_markdown(tables["objects_class_source"]),
        "",
        df_to_markdown(tables["owner_class_source"]),
        "",
        "## 3. Box geometry",
        "",
        "Sizes are given at native resolution and as seen by the detector at 640 px "
        "(longest side).",
        "",
        df_to_markdown(tables["box_stats"], 3),
        "",
        "COCO size buckets at 640 input (share of boxes per class):",
        "",
        df_to_markdown(tables["size_buckets_640"], 3),
        "",
        img("rel_area_by_class"),
        "",
        img("plate_width"),
        "",
        img("plate_heatmap") + " " + img("vehicle_heatmap"),
        "",
        img("vehicles_per_image"),
        "",
        "## 4. Images",
        "",
        df_to_markdown(tables["resolution_source"], 2),
        "",
        "## 5. Plate text (OCR ground truth)",
        "",
        df_to_markdown(pd.DataFrame.from_dict(text, orient="index", columns=["value"]), 3),
        "",
        img("images_per_plate"),
        "",
        img("states"),
        "",
        img("chars"),
        "",
        "Most frequent transcriptions failing validation (label noise):",
        "",
        df_to_markdown(tables["invalid_plates"]),
        "",
        "## 6. Split balance (grouped by plate, stratified by source)",
        "",
        df_to_markdown(tables["split_balance"]),
        "",
        "## 7. Review backlog (what is still unreviewed)",
        "",
        "Vehicles = distinct plates (all frames of a vehicle get one decision). Review order: "
        "test, then val, then train.",
        "",
        df_to_markdown(backlog) if len(backlog) else "Nothing left to review.",
        "",
    ]
    (out / "data_analysis.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Report: {out / 'data_analysis.md'}  ({len(figs)} figures, {len(tables)} tables)")


if __name__ == "__main__":
    main()
