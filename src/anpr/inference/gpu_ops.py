"""Tensor image operations for the GPU inference pipeline (pure PyTorch, any device).

Frames stay on the GPU from decode to model input: NV12 (NVDEC output) -> RGB, resize to the
detector resolution, ImageNet normalisation, and per-vehicle crops cut from the full-resolution
frame. Every function also runs on CPU tensors, which is how the unit tests exercise them.

Resizing matches RF-DETR's own preprocessing (bilinear, ``align_corners=False``, no
antialiasing), so the engine sees the same input as with the reference ``RFDETRInference``.
"""

from __future__ import annotations

import functools
from typing import Sequence, Tuple

import torch
import torch.nn.functional as F  # noqa: N812 - PyTorch convention

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# (Kr, Kb) luma coefficients of the YCbCr colour matrices.
_LUMA = {"bt601": (0.299, 0.114), "bt709": (0.2126, 0.0722)}


def nv12_to_rgb(
    nv12: torch.Tensor, matrix: str = "bt709", full_range: bool = False
) -> torch.Tensor:
    """Convert an NV12 frame to an RGB ``uint8`` tensor of shape ``(3, H, W)``.

    NV12 holds a full-resolution Y plane followed by a half-resolution interleaved UV plane,
    i.e. a ``(H * 3 / 2, W)`` byte array. Chroma is upsampled by pixel replication, as most
    decoders' default conversions do.

    Args:
        nv12: ``uint8`` tensor ``(H * 3 // 2, W)``.
        matrix: ``"bt709"`` (HD/4K video) or ``"bt601"`` (SD video).
        full_range: True for full-range (0-255) YUV, False for limited (16-235) range.

    Returns:
        ``uint8`` RGB tensor ``(3, H, W)`` on the input's device.
    """
    if nv12.ndim != 2 or nv12.shape[0] % 3:
        raise ValueError(f"NV12 frame must be (H*3/2, W), got {tuple(nv12.shape)}")
    h = nv12.shape[0] * 2 // 3
    w = nv12.shape[1]
    # fp16 on GPU: integer pixel values are exact, rounding error < 0.25 grey level
    dt = torch.float16 if nv12.is_cuda else torch.float32
    y = nv12[:h].to(dt)
    uv = nv12[h:].view(h // 2, w // 2, 2).permute(2, 0, 1).to(dt) - 128.0
    if not full_range:
        y = (y - 16.0) * (255.0 / 219.0)
        uv = uv * (255.0 / 224.0)
    kr, kb = _LUMA[matrix]
    kg = 1.0 - kr - kb
    u, v = uv[0], uv[1]
    # chroma terms at half resolution (4x fewer pixels), then upsampled by replication
    chroma = torch.stack(
        (
            2.0 * (1.0 - kr) * v,
            -(2.0 * kb * (1.0 - kb) / kg) * u - (2.0 * kr * (1.0 - kr) / kg) * v,
            2.0 * (1.0 - kb) * u,
        )
    )
    chroma = chroma.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)
    return chroma.add_(y).round_().clamp_(0, 255).to(torch.uint8)


def bgr_hwc_to_rgb_chw(frame: torch.Tensor) -> torch.Tensor:
    """Turn an OpenCV-style ``(H, W, 3)`` BGR tensor into ``(3, H, W)`` RGB (a view)."""
    return frame.permute(2, 0, 1).flip(0)


@functools.lru_cache(maxsize=16)
def _affine_norm(
    mean: Tuple[float, ...], std: Tuple[float, ...], device: str
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return per-channel ``(scale, shift)`` with ``(x / 255 - mean) / std == x * scale + shift``.

    Cached per device: creating a CUDA tensor from Python values is a *synchronous* copy that
    waits for all queued work on the stream, so it must never happen per frame.
    """
    m = torch.tensor(mean, dtype=torch.float32)
    s = torch.tensor(std, dtype=torch.float32)
    scale = (1.0 / (255.0 * s)).view(1, 3, 1, 1).to(device)
    shift = (-m / s).view(1, 3, 1, 1).to(device)
    return scale, shift


def _normalize_(x: torch.Tensor, mean: Sequence[float], std: Sequence[float]) -> torch.Tensor:
    """Normalise a float ``(B, 3, H, W)`` tensor of 0-255 values in place (one fused pass)."""
    scale, shift = _affine_norm(tuple(mean), tuple(std), str(x.device))
    return x.mul_(scale).add_(shift)


def resize_normalize(
    images: torch.Tensor,
    size: Tuple[int, int],
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
    compute_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Resize ``uint8`` RGB images to ``size`` and normalise them for the detector.

    Args:
        images: ``uint8`` tensor ``(3, H, W)`` or ``(B, 3, H, W)``.
        size: Output ``(height, width)``.
        mean: Per-channel mean (after scaling to ``[0, 1]``).
        std: Per-channel standard deviation.
        compute_dtype: Dtype of the resize (fp16 halves the memory traffic of 4K frames; uint8
            values are exact in fp16). CPU tensors always use float32.

    Returns:
        ``float32`` tensor ``(B, 3, size[0], size[1])``, contiguous.
    """
    x = images if images.ndim == 4 else images.unsqueeze(0)
    dtype = compute_dtype if x.is_cuda else torch.float32
    x = x.to(dtype)
    if tuple(x.shape[-2:]) != tuple(size):
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False, antialias=False)
    return _normalize_(x.float(), mean, std).contiguous()


def crop_batch(
    frame: torch.Tensor,
    boxes: Sequence[Tuple[int, int, int, int]],
    size: Tuple[int, int],
    out: torch.Tensor | None = None,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> torch.Tensor:
    """Cut integer boxes out of a full-resolution frame and stack them as one model batch.

    Each crop is resized into its batch row; the batch is then normalised in a single pass.
    No host synchronisation happens, so the work queues asynchronously on the current stream.

    Args:
        frame: ``uint8`` RGB frame ``(3, H, W)``.
        boxes: Integer crop boxes ``(x1, y1, x2, y2)`` inside the frame.
        size: Model input ``(height, width)``.
        out: Optional preallocated ``float32`` buffer with at least ``len(boxes)`` rows.
        mean: Per-channel mean.
        std: Per-channel standard deviation.

    Returns:
        ``float32`` tensor ``(len(boxes), 3, size[0], size[1])`` (a view of ``out``).
    """
    n = len(boxes)
    if out is None:
        out = torch.empty((n, 3, *size), dtype=torch.float32, device=frame.device)
    dtype = torch.float16 if frame.is_cuda else torch.float32
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        crop = frame[:, y1:y2, x1:x2].unsqueeze(0).to(dtype)
        out[i : i + 1] = F.interpolate(
            crop, size=size, mode="bilinear", align_corners=False, antialias=False
        )
    return _normalize_(out[:n], mean, std)


def downscale(x: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Area-like downscale of a float ``(B, C, H, W)`` tensor to ``(height, width)``.

    Integer factors (4K -> 1080p is exactly 2:1) use average pooling, an exact area average
    that is much cheaper than antialiased interpolation; other sizes use antialiased bilinear.
    """
    h, w = x.shape[-2:]
    if (h, w) == (height, width):
        return x
    if h % height == 0 and w % width == 0 and h // height == w // width:
        return F.avg_pool2d(x, kernel_size=h // height)
    return F.interpolate(
        x, size=(height, width), mode="bilinear", antialias=True, align_corners=False
    )


def to_display_bgr(frame: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Downscale an RGB ``(3, H, W)`` frame for the output video as ``uint8`` ``(h, w, 3)`` BGR."""
    x = frame.unsqueeze(0)
    if tuple(x.shape[-2:]) != (height, width):
        dtype = torch.float16 if x.is_cuda else torch.float32
        x = downscale(x.to(dtype), height, width).round_().clamp_(0, 255)
    return x[0].flip(0).permute(1, 2, 0).to(torch.uint8).contiguous()


class StreamWaiter:
    """Wait for a CUDA stream without spinning a CPU core.

    ``Stream.synchronize()`` busy-waits by default. On a laptop the CPU and GPU share one power
    budget, so spinning threads cost GPU clock speed, and they starve the decode/encode
    threads. A *blocking* CUDA event makes the waiting thread sleep until the GPU signals.
    """

    def __init__(self) -> None:
        self._event = torch.cuda.Event(blocking=True)

    def wait(self, stream: torch.cuda.Stream) -> None:
        """Block (sleeping) until all work queued on ``stream`` so far has finished."""
        self._event.record(stream)
        self._event.synchronize()


def _sample_axis(start: torch.Tensor, stop: torch.Tensor, n_out: int):
    """Per-box source indices and weights along one axis (OpenCV ``INTER_LINEAR`` rules)."""
    i = torch.arange(n_out, device=start.device, dtype=torch.float32)
    length = (stop - start)[:, None]
    pos = (i[None] + 0.5) * (length / n_out) - 0.5
    pos = torch.minimum(pos.clamp_min(0), length - 1)  # clamp to the crop, like OpenCV
    lo = pos.floor()
    hi = torch.minimum(lo + 1, length - 1)
    return (lo + start[:, None]).long(), (hi + start[:, None]).long(), pos - lo


def bilinear_crops(
    frame: torch.Tensor, boxes: torch.Tensor, size: Tuple[int, int], out: torch.Tensor
) -> torch.Tensor:
    """Resize integer boxes of a frame into ``out[:n]`` exactly like per-crop ``cv2.resize``.

    Equivalent to cutting ``frame[:, y1:y2, x1:x2]`` and resizing each crop with bilinear
    interpolation (OpenCV ``INTER_LINEAR`` / ``F.interpolate(align_corners=False)``: half-pixel
    centres, samples clamped to the crop), for all boxes in one batch of static-shape kernels,
    so it can be captured in a CUDA graph.

    Why not ``torchvision.ops.roi_align`` on the fp16 frame: it computes the sample coordinates
    in the input dtype, and fp16 resolves only 2 px between x = 2048 and 4096, so crops from the
    right half of a 4K frame were sampled up to 2 px off (enough to jitter character strokes on
    a 128 px wide OCR input). Here coordinates and weights are fp32; only the pixel values are
    read from the fp16 frame (integers 0..255, exact in fp16).

    Args:
        frame: ``(C, H, W)`` frame (any dtype).
        boxes: ``(n, 4)`` float32 integer-valued ``(x1, y1, x2, y2)`` on the frame's device.
        size: Output ``(height, width)``.
        out: Buffer with at least ``n`` rows of shape ``(C, height, width)``.

    Returns:
        ``out[:n]``.
    """
    n = boxes.shape[0]
    x1, y1, x2, y2 = boxes.unbind(1)
    r0, r1, fy = _sample_axis(y1, y2, size[0])  # (n, h)
    c0, c1, fx = _sample_axis(x1, x2, size[1])  # (n, w)
    fy, fx = fy[None, :, :, None], fx[None, :, None, :]

    def gather(rows: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
        return frame[:, rows[:, :, None], cols[:, None, :]].float()  # (C, n, h, w)

    top = gather(r0, c0) * (1 - fx) + gather(r0, c1) * fx
    bottom = gather(r1, c0) * (1 - fx) + gather(r1, c1) * fx
    dst = out[:n]
    dst.copy_((top * (1 - fy) + bottom * fy).permute(1, 0, 2, 3))
    return dst
