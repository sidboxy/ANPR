"""Training data for the plate recognisers: crop sampling, augmentation, balanced sampling.

Every sample starts from the stored *context crop* (plate + 25% margin):

* Training cuts a randomly jittered box (loose, tight or slightly clipped, shifted), imitating
  the stage-2 detector's boxes, then applies geometric and photometric augmentation. The
  CarLongPlate source is many views of few cars, so augmentation carries most of the
  generalisation.
* Evaluation cuts the fixed box (tight + 5%), exactly like :func:`crops.eval_crop`.

Images are resized (stretched) to ``height x width`` and scaled to ``[-1, 1]``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd

from anpr.geometry import Box
from anpr.recognition.crops import EVAL_PAD, crop_box, pad_box


@dataclass(frozen=True)
class AugmentConfig:
    """Augmentation strengths (probabilities and ranges)."""

    pad_range: Tuple[float, float] = (0.0, 0.15)  # per-side margin as a fraction of size
    shift: float = 0.03  # max box shift as a fraction of size
    rotate_deg: float = 6.0
    shear: float = 0.15
    p_blur: float = 0.3
    p_downscale: float = 0.3
    downscale_range: Tuple[float, float] = (0.4, 0.9)
    p_jpeg: float = 0.3
    p_gray: float = 0.15
    p_noise: float = 0.2
    brightness: float = 0.35
    contrast: float = 0.35


def jitter_box(
    box: Box, width: int, height: int, rng: np.random.Generator, cfg: AugmentConfig
) -> Tuple[int, int, int, int]:
    """Randomly loosen / tighten and shift a plate box, clipped to the image (integers)."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    pads = rng.uniform(*cfg.pad_range, size=4)
    dx, dy = rng.uniform(-cfg.shift, cfg.shift, size=2) * (w, h)
    nx1 = int(np.floor(x1 - pads[0] * w + dx))
    ny1 = int(np.floor(y1 - pads[1] * h + dy))
    nx2 = int(np.ceil(x2 + pads[2] * w + dx))
    ny2 = int(np.ceil(y2 + pads[3] * h + dy))
    nx1, ny1 = max(0, nx1), max(0, ny1)
    nx2, ny2 = min(width, max(nx2, nx1 + 2)), min(height, max(ny2, ny1 + 2))
    return nx1, ny1, nx2, ny2


def random_affine(
    image: np.ndarray, box: Box, rng: np.random.Generator, cfg: AugmentConfig
) -> np.ndarray:
    """Rotate and shear the context crop about the plate centre (border replicated)."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    m = cv2.getRotationMatrix2D((cx, cy), rng.uniform(-cfg.rotate_deg, cfg.rotate_deg), 1.0)
    shear = rng.uniform(-cfg.shear, cfg.shear)
    m[0, 1] += shear
    m[0, 2] -= shear * cy
    return cv2.warpAffine(
        image, m, (image.shape[1], image.shape[0]), borderMode=cv2.BORDER_REPLICATE
    )


def photometric(image: np.ndarray, rng: np.random.Generator, cfg: AugmentConfig) -> np.ndarray:
    """Brightness / contrast, blur, resolution loss, JPEG artefacts, grey, sensor noise."""
    out = image.astype(np.float32)
    alpha = 1 + rng.uniform(-cfg.contrast, cfg.contrast)
    beta = 255 * rng.uniform(-cfg.brightness, cfg.brightness) / 2
    out = np.clip((out - 128) * alpha + 128 + beta, 0, 255).astype(np.uint8)
    h, w = out.shape[:2]
    if rng.random() < cfg.p_downscale:
        s = rng.uniform(*cfg.downscale_range)
        small = cv2.resize(out, (max(2, int(w * s)), max(2, int(h * s))), cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    elif rng.random() < cfg.p_blur:  # never both: together they erase small characters
        out = cv2.GaussianBlur(out, (3, 3), 0)
    if rng.random() < cfg.p_jpeg:
        q = int(rng.integers(25, 90))
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if rng.random() < cfg.p_gray:
        out = cv2.cvtColor(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    if rng.random() < cfg.p_noise:
        noise = rng.normal(0, rng.uniform(3, 12), out.shape)
        out = np.clip(out + noise, 0, 255).astype(np.uint8)
    return out


def to_input(crop: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """Resize a BGR crop to ``(height, width)`` and return a CHW float32 RGB array in [-1, 1]."""
    h, w = size
    img = cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
    return np.ascontiguousarray(img.transpose(2, 0, 1))


def source_balanced_weights(sources: Sequence[str]) -> np.ndarray:
    """Per-sample weights giving every data source the same total sampling weight."""
    s = pd.Series(list(sources))
    counts = s.map(s.value_counts())
    return (1.0 / counts.to_numpy(dtype=np.float64)) / s.nunique()


class PlateCropDataset:
    """Map-style dataset of ``(image CHW float32, text)`` pairs (images cached in memory).

    Args:
        rows: Rows of ``manifest_ocr.csv``.
        root: Folder the ``crop_path`` column is relative to.
        size: Network input ``(height, width)``.
        train: Random box jitter + augmentation if True, else the fixed evaluation crop.
        aug: Augmentation settings.
        seed: Seed of the evaluation generator (training augmentation is not seeded).
    """

    def __init__(
        self,
        rows: pd.DataFrame,
        root: Path,
        size: Tuple[int, int] = (32, 128),
        train: bool = False,
        aug: AugmentConfig = AugmentConfig(),
        seed: int = 0,
    ) -> None:
        records = rows.to_dict("records")
        self.images: List[np.ndarray] = [
            cv2.imread(str(Path(root) / r["crop_path"])) for r in records
        ]
        self.boxes: List[Box] = [crop_box(r) for r in records]
        self.texts: List[str] = [str(r["text"]) for r in records]
        self.sources: List[str] = [str(r["source"]) for r in records]
        self.size, self.train, self.aug = size, train, aug
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.texts)

    def crop(self, i: int, rng: np.random.Generator) -> np.ndarray:
        """Return the (augmented, if training) plate crop of sample ``i`` as BGR."""
        image, box = self.images[i], self.boxes[i]
        h, w = image.shape[:2]
        if not self.train:
            x1, y1, x2, y2 = pad_box(box, EVAL_PAD, w, h)
            return image[y1:y2, x1:x2]
        image = random_affine(image, box, rng, self.aug)
        x1, y1, x2, y2 = jitter_box(box, w, h, rng, self.aug)
        return photometric(image[y1:y2, x1:x2], rng, self.aug)

    def __getitem__(self, i: int) -> Tuple[np.ndarray, str]:
        # Fresh OS entropy per training sample: DataLoader workers start from copies of the
        # same object, so a shared seeded generator would repeat augmentations across workers.
        rng = np.random.default_rng() if self.train else self._rng
        return to_input(self.crop(i, rng), self.size), self.texts[i]


def collate(batch: Sequence[Tuple[np.ndarray, str]]):
    """Stack images into a float tensor and keep the texts as a list."""
    import torch

    images, texts = zip(*batch)
    return torch.from_numpy(np.stack(images)), list(texts)
