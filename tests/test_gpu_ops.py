import numpy as np
import pytest
import torch
import torch.nn.functional as F  # noqa: N812

from anpr.inference.gpu_ops import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    bgr_hwc_to_rgb_chw,
    crop_batch,
    nv12_to_rgb,
    resize_normalize,
    to_display_bgr,
)
from anpr.inference.trt_runner import decode_outputs


def _nv12(y: int, u: int, v: int, h: int = 4, w: int = 4) -> torch.Tensor:
    frame = torch.empty((h * 3 // 2, w), dtype=torch.uint8)
    frame[:h] = y
    uv = frame[h:].view(h // 2, w // 2, 2)
    uv[..., 0], uv[..., 1] = u, v
    return frame


@pytest.mark.parametrize(
    ("yuv", "rgb"),
    [
        ((16, 128, 128), (0, 0, 0)),  # limited-range black
        ((235, 128, 128), (255, 255, 255)),  # limited-range white
        ((63, 102, 240), (255, 0, 0)),  # BT.709 red
    ],
)
def test_nv12_to_rgb_reference_colours(yuv, rgb):
    out = nv12_to_rgb(_nv12(*yuv))
    assert out.shape == (3, 4, 4) and out.dtype == torch.uint8
    assert np.abs(out[:, 0, 0].numpy().astype(int) - np.array(rgb)).max() <= 2


def test_nv12_rejects_bad_shape():
    with pytest.raises(ValueError):
        nv12_to_rgb(torch.zeros((5, 4), dtype=torch.uint8))


def test_resize_normalize_matches_reference():
    img = torch.randint(0, 256, (3, 40, 60), dtype=torch.uint8)
    out = resize_normalize(img, (20, 30))
    ref = F.interpolate(img[None].float(), size=(20, 30), mode="bilinear", align_corners=False)
    ref = (ref / 255 - torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)) / torch.tensor(
        IMAGENET_STD
    ).view(1, 3, 1, 1)
    assert out.shape == (1, 3, 20, 30) and out.dtype == torch.float32
    assert torch.allclose(out, ref, atol=1e-5)


def test_crop_batch_equals_per_crop_resize():
    frame = torch.randint(0, 256, (3, 50, 80), dtype=torch.uint8)
    boxes = [(0, 0, 40, 30), (10, 5, 70, 50)]
    out = torch.empty((4, 3, 16, 16))
    batch = crop_batch(frame, boxes, (16, 16), out=out)
    assert batch.shape == (2, 3, 16, 16) and batch.data_ptr() == out.data_ptr()
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        assert torch.allclose(batch[i], resize_normalize(frame[:, y1:y2, x1:x2], (16, 16))[0])


def test_bgr_to_rgb_and_display_roundtrip():
    bgr = torch.zeros((4, 6, 3), dtype=torch.uint8)
    bgr[..., 0] = 200  # blue channel in OpenCV order
    rgb = bgr_hwc_to_rgb_chw(bgr)
    assert rgb.shape == (3, 4, 6) and int(rgb[2, 0, 0]) == 200
    back = to_display_bgr(rgb, 6, 4)
    assert torch.equal(back, bgr)
    assert to_display_bgr(rgb, 2, 2).shape == (2, 2, 3)


def test_decode_outputs_drops_no_object_slot_and_scales_boxes():
    boxes = np.zeros((1, 3, 4), np.float32)
    boxes[0, 0] = [0.5, 0.5, 0.2, 0.4]  # cx, cy, w, h (normalised)
    logits = np.full((1, 3, 3), -10.0, np.float32)
    logits[0, 0, 1] = 2.0  # class 1 ("plate"), sigmoid ~0.88
    logits[0, 1, 2] = 10.0  # no-object slot only: must be ignored
    (preds,) = decode_outputs(boxes, logits, [(200, 100)], num_classes=2, conf=0.5)
    assert len(preds) == 1
    p = preds[0]
    assert p.class_id == 1 and p.score == pytest.approx(1 / (1 + np.exp(-2.0)), rel=1e-5)
    assert p.box == pytest.approx((80, 30, 120, 70))
