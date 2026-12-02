"""End-to-end auto-labelling of vehicles for a plate-only Pascal-VOC dataset.

Steps per image:

1. Parse the VOC plate annotation and load the image (EXIF-aware, unicode-safe).
2. Reconcile the XML image size with the real image size and rescale plate boxes if needed.
3. Run every pretrained detector (results cached on disk, so re-tiering is instant).
4. Fuse detections across models (WBF) and decide labels and a quality tier.
5. Export the image, YOLO labels (vehicles + plate), a manifest row and a review overlay.

The source dataset is only ever read; all outputs go to ``out_dir``.
"""

from __future__ import annotations

import json
import logging
import random
import re
import shutil
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from anpr.classes import CLASS_NAMES, CLASS_TO_ID
from anpr.data.autolabel import LabelDecision, Tier, TierConfig, decide_labels
from anpr.data.plate_text import is_unreadable, is_valid_plate, normalize_plate, plate_state
from anpr.data.voc import VocRecord, find_unannotated_images, iter_voc_dataset
from anpr.data.yolo_io import write_dataset_yaml, write_yolo_labels
from anpr.geometry import Box, Detection, box_area, clip_box, fuse_detections, scale_box
from anpr.utils.viz import draw_autolabel

LOGGER = logging.getLogger(__name__)

#: Size-check flags that make the plate box untrustworthy and force a review.
BLOCKING_SIZE_FLAGS = frozenset(
    {"exif_rotation_suspect", "voc_size_mismatch", "invalid_plate_box"}
)


@dataclass
class AutoLabelConfig:
    """Configuration of an auto-labelling run.

    Attributes:
        src_root: Root of the read-only source dataset (VOC XML next to images).
        out_dir: Output directory.
        fuse_iou: IoU threshold for cross-model box fusion.
        tiers: Tier thresholds.
        save_review_images: Write overlays for ``review``/``reject`` images.
        accept_sample_size: Number of random ``accept`` overlays saved for a QA audit.
        limit: Process only the first N annotations (for smoke tests).
        seed: Random seed (QA sampling).
    """

    src_root: Path
    out_dir: Path
    fuse_iou: float = 0.55
    tiers: TierConfig = field(default_factory=TierConfig)
    save_review_images: bool = True
    accept_sample_size: int = 100
    limit: Optional[int] = None
    seed: int = 42


# --------------------------------------------------------------------------------------------
# Pure helpers (unit-tested)
# --------------------------------------------------------------------------------------------


def make_image_id(image_path: Path, src_root: Path, max_len: int = 120) -> str:
    """Build a filesystem-safe, readable id from an image's path relative to ``src_root``.

    Example:
        ``State-wise_OLX/AN/AN1.jpg`` -> ``State-wise_OLX__AN__AN1``
    """
    rel = Path(image_path).relative_to(src_root).with_suffix("")
    raw = "__".join(rel.parts)
    return re.sub(r"[^A-Za-z0-9_-]+", "_", raw)[:max_len]


def reconcile_plate_boxes(
    voc_size: Tuple[int, int], image_size: Tuple[int, int], boxes: Sequence[Box]
) -> Tuple[List[Box], List[str]]:
    """Map plate boxes from the annotation's image size onto the real image size.

    Annotation tools sometimes record a stale size (image resized after labelling) or ignore
    EXIF orientation. Boxes are rescaled when the aspect ratio matches; otherwise the image is
    flagged.

    Args:
        voc_size: ``(width, height)`` stored in the XML.
        image_size: ``(width, height)`` of the decoded image.
        boxes: Plate boxes in XML coordinates.

    Returns:
        The (possibly rescaled and clipped) boxes and a list of flags.
    """
    (vw, vh), (iw, ih) = voc_size, image_size
    flags: List[str] = []
    out = list(boxes)
    if vw <= 0 or vh <= 0:
        flags.append("voc_size_missing")
    elif (vw, vh) != (iw, ih):
        if (vw, vh) == (ih, iw) and vw != vh:
            flags.append("exif_rotation_suspect")
        elif abs(vw / vh - iw / ih) / (iw / ih) < 0.02:
            out = [scale_box(b, iw / vw, ih / vh) for b in out]
            flags.append("voc_size_rescaled")
        else:
            flags.append("voc_size_mismatch")
    out = [clip_box(b, iw, ih) for b in out]
    if any(box_area(b) <= 0 for b in out):
        flags.append("invalid_plate_box")
    return out, flags


def read_image(path: Path) -> Optional[np.ndarray]:
    """Read an image as BGR, robust to non-ASCII Windows paths. Returns None on failure."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


# --------------------------------------------------------------------------------------------
# Prediction cache
# --------------------------------------------------------------------------------------------


class PredictionCache:
    """Append-only JSONL cache of raw detections per model, keyed by image id."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._data: Dict[str, Dict[str, List[Detection]]] = {}

    def _path(self, model: str) -> Path:
        return self.cache_dir / f"{model}.jsonl"

    def _load(self, model: str) -> Dict[str, List[Detection]]:
        if model not in self._data:
            entries: Dict[str, List[Detection]] = {}
            path = self._path(model)
            if path.exists():
                for line in path.read_text(encoding="utf-8").splitlines():
                    rec = json.loads(line)
                    entries[rec["image_id"]] = [
                        Detection(tuple(d[:4]), d[4], d[5], model) for d in rec["dets"]
                    ]
            self._data[model] = entries
        return self._data[model]

    def get(self, model: str, image_id: str) -> Optional[List[Detection]]:
        """Return cached detections, or None if the image was not processed by ``model``."""
        return self._load(model).get(image_id)

    def put(self, model: str, image_id: str, dets: List[Detection]) -> None:
        """Store detections in memory and append them to the model's JSONL file."""
        self._load(model)[image_id] = dets
        rec = {"image_id": image_id, "dets": [[*d.box, d.score, d.label] for d in dets]}
        with self._path(model).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")


# --------------------------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------------------------


def _manifest_row(
    image_id: str,
    record: VocRecord,
    src_root: Path,
    image_size: Tuple[int, int],
    plate_boxes: List[Box],
    decision: LabelDecision,
    size_flags: List[str],
) -> Dict[str, object]:
    rel = record.image_path.relative_to(src_root) if record.image_path else None
    text = record.plates[0].text if record.plates else ""
    owner = decision.owner
    return {
        "image_id": image_id,
        "source": rel.parts[0] if rel else "",
        "src_path": str(rel).replace("\\", "/") if rel else "",
        "width": image_size[0],
        "height": image_size[1],
        "n_plates": len(record.plates),
        "plate_text_raw": text,
        "plate_text": normalize_plate(text),
        "plate_valid": is_valid_plate(text),
        "plate_unreadable": is_unreadable(text),
        "plate_state": plate_state(text) or "",
        "plate_box": json.dumps([round(v, 1) for v in plate_boxes[0]]) if plate_boxes else "",
        "plate_rel_area": (
            box_area(plate_boxes[0]) / (image_size[0] * image_size[1]) if plate_boxes else 0.0
        ),
        "n_vehicles": len(decision.vehicles),
        "vehicle_classes": ";".join(v.label for v in decision.vehicles),
        "owner_class": owner.label if owner else "",
        "owner_score": round(owner.score, 4) if owner else 0.0,
        "owner_n_models": owner.n_sources if owner else 0,
        "owner_rel_area": (
            box_area(owner.box) / (image_size[0] * image_size[1]) if owner else 0.0
        ),
        "tier": decision.tier.value,
        "reasons": ";".join(decision.reasons),
        "size_flags": ";".join(size_flags),
    }


def run_autolabel(config: AutoLabelConfig, detectors: Sequence) -> pd.DataFrame:
    """Auto-label vehicles for every annotated image under ``config.src_root``.

    Args:
        config: Run configuration.
        detectors: Objects with a ``name`` attribute and a ``predict(image_bgr)`` method
            returning a list of :class:`~anpr.geometry.Detection` (see
            :class:`anpr.detection.pretrained.PretrainedVehicleDetector`). Detectors are only
            called for images missing from the cache, so an empty cache is filled lazily.

    Returns:
        The manifest as a DataFrame (also written to ``out_dir/manifest.csv``).
    """
    src_root, out_dir = Path(config.src_root), Path(config.out_dir)
    images_dir, labels_dir = out_dir / "images", out_dir / "labels"
    for d in (images_dir, labels_dir):
        d.mkdir(parents=True, exist_ok=True)
    cache = PredictionCache(out_dir / "cache")
    n_models = len(detectors)

    records = list(iter_voc_dataset(src_root))
    if config.limit:
        records = records[: config.limit]

    rows: List[Dict[str, object]] = []
    accept_overlays: List[Tuple[str, np.ndarray]] = []
    issues: Counter = Counter()
    seen_ids: set[str] = set()

    for record in tqdm(records, desc="auto-label", unit="img"):
        if record.image_path is None:
            issues["xml_without_image"] += 1
            continue
        image = read_image(record.image_path)
        if image is None:
            issues["unreadable_image"] += 1
            LOGGER.warning("Cannot read %s", record.image_path)
            continue

        image_id = make_image_id(record.image_path, src_root)
        if image_id in seen_ids:
            image_id = f"{image_id}_{len(seen_ids)}"
        seen_ids.add(image_id)

        h, w = image.shape[:2]
        plate_boxes, size_flags = reconcile_plate_boxes(
            (record.width, record.height), (w, h), [p.box for p in record.plates]
        )

        dets_by_model: Dict[str, List[Detection]] = {}
        for det in detectors:
            cached = cache.get(det.name, image_id)
            if cached is None:
                cached = det.predict(image)
                cache.put(det.name, image_id, cached)
            dets_by_model[det.name] = cached

        fused = fuse_detections(dets_by_model, iou_threshold=config.fuse_iou)
        decision = decide_labels(plate_boxes, fused, n_models, config.tiers)
        blocking = sorted(BLOCKING_SIZE_FLAGS.intersection(size_flags))
        if blocking:
            decision.reasons = sorted(set(decision.reasons) | set(blocking))
            if decision.tier is Tier.ACCEPT:
                decision.tier = Tier.REVIEW

        # Export image + YOLO labels (vehicles first, then plates).
        dst_image = images_dir / f"{image_id}{record.image_path.suffix.lower()}"
        if not dst_image.exists():
            shutil.copy2(record.image_path, dst_image)
        objects = [(CLASS_TO_ID[v.label], v.box) for v in decision.vehicles]
        objects += [(CLASS_TO_ID["plate"], b) for b in plate_boxes if box_area(b) > 0]
        write_yolo_labels(labels_dir / f"{image_id}.txt", objects, w, h)

        rows.append(
            _manifest_row(image_id, record, src_root, (w, h), plate_boxes, decision, size_flags)
        )

        if config.save_review_images:
            plates = list(zip(plate_boxes, (p.text for p in record.plates)))
            banner = f"{decision.tier.value}: {', '.join(decision.reasons) or 'ok'}"
            overlay = draw_autolabel(
                image, plates, decision.vehicles, decision.owner, n_models, banner
            )
            if decision.tier is Tier.ACCEPT:
                accept_overlays.append((image_id, overlay))
            else:
                _save_overlay(
                    out_dir / "review" / decision.tier.value / f"{image_id}.jpg", overlay
                )

    # Random QA sample of accepted images for a manual precision audit.
    rng = random.Random(config.seed)
    for image_id, overlay in rng.sample(
        accept_overlays, min(config.accept_sample_size, len(accept_overlays))
    ):
        _save_overlay(out_dir / "review" / "accept_sample" / f"{image_id}.jpg", overlay)

    manifest = pd.DataFrame(rows)
    manifest.to_csv(out_dir / "manifest.csv", index=False)
    write_dataset_yaml(
        out_dir / "dataset_all.yaml", out_dir, {"train": "images", "val": "images"}, CLASS_NAMES
    )
    _write_summary(out_dir, config, manifest, issues, find_unannotated_images(src_root), detectors)
    return manifest


def _save_overlay(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if ok:
        buf.tofile(str(path))


def _write_summary(
    out_dir: Path,
    config: AutoLabelConfig,
    manifest: pd.DataFrame,
    issues: Counter,
    unannotated: List[Path],
    detectors: Sequence,
) -> None:
    reasons: Counter = Counter()
    for r in manifest.get("reasons", pd.Series(dtype=str)).fillna(""):
        reasons.update(x for x in str(r).split(";") if x)
    summary = {
        "n_images": int(len(manifest)),
        "tiers": manifest["tier"].value_counts().to_dict() if len(manifest) else {},
        "tiers_by_source": (
            manifest.groupby("source")["tier"]
            .value_counts()
            .unstack(fill_value=0)
            .to_dict("index")
            if len(manifest)
            else {}
        ),
        "owner_class": manifest["owner_class"].replace("", "none").value_counts().to_dict()
        if len(manifest)
        else {},
        "review_reasons": dict(reasons.most_common()),
        "data_issues": dict(issues),
        "unannotated_images": [str(p.relative_to(config.src_root)) for p in unannotated],
        "detectors": [getattr(d, "config", None) and asdict(d.config) for d in detectors],
        "tier_config": asdict(config.tiers),
        "fuse_iou": config.fuse_iou,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
