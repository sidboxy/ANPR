"""Throughput-oriented two-pass ANPR video pipeline: NVDEC -> multi-stream TensorRT -> encoder.

Architecture (every arrow is a bounded queue, so no stage can run ahead and exhaust memory)::

    decode thread            lane threads (N)                         encoder PROCESS
    -------------            ----------------                         ---------------
    NVDEC (AV1/H.264/HEVC)   wait frame event on own CUDA stream      reorder by frame index
    -> NV12 on GPU           stage 1: resize+normalise on GPU,        draw boxes
    -> RGB into GPU ring        TensorRT batch 1 -> car boxes         encode (OpenCV)
       slot, record event    stage 2: crop all cars from the 4K       save per-frame JSONL
                                frame on GPU -> ONE TensorRT batch
                                -> plates
                             stage 3: cut every plate from the frame   track cars (IoU)
                                on GPU -> ONE OCR TensorRT batch      vote plate text per
                                (SVTRv2-T) -> text + confidence       track, write plates.csv
                             display frame: GPU downscale -> shared
                                memory slot (pinned, async D2H)

* **Frames never visit the CPU before inference.** NVDEC decodes straight into GPU memory and
  converts to planar RGB in a fused kernel (~3 ms per 4K frame on an RTX 2050); resizing,
  normalisation and car crops are GPU kernels. (OpenCV decoding
  into *pinned* buffers + asynchronous upload is the fallback for codecs/sources NVDEC cannot
  read.)
* **The GPU is never idle waiting for Python.** Each lane has its own CUDA stream, TensorRT
  execution context and preallocated buffers. Stage 2 needs the stage-1 car boxes on the host
  (a per-frame sync); while one lane waits, the other lanes' kernels run, so with 2-3 lanes the
  GPU always has queued work.
* **Batching:** all cars of a frame go through the engine as one batch (dynamic batch 1..8),
  and all plates of a frame through the OCR engine as one batch (1..16).
* **OCR on every plate, every frame; the decision per car.** Reading a plate costs ~1 ms of
  GPU time against ~55 ms of detection per 4K frame, so the lanes read every detected plate
  and the encoder process (which already sees frames in order) tracks cars and votes over all
  readings of a track (:mod:`anpr.recognition.voting`). Voting beats picking one "best" crop:
  a single frame is often blurred or partial, while the same string read on many frames is
  reliable.
* **CUDA graphs:** every engine launch replays a graph captured per batch size, so a launch
  never blocks the CPU (on Windows/WDDM a plain TensorRT enqueue of this model blocks for the
  whole inference) and per-kernel launch gaps disappear (see
  :class:`anpr.inference.trt_runner.TrtLane`).
* **No spinning:** every wait uses a blocking CUDA event (the thread sleeps), which keeps
  CPU power - shared with the GPU on a laptop - and CPU time for the decode/encode threads.
* **Encoding in a separate process** (:mod:`anpr.inference.encoder_process`): drawing and
  CPU encoding no longer compete for the GIL with the GPU-feeding threads. Display frames go
  through shared memory registered as CUDA pinned memory, so the GPU writes them directly.
* **Pinned memory** for every device<->host copy (display frames, engine outputs), so copies
  are asynchronous and overlap compute.

The per-frame detection logic (vehicle filtering, crop padding, plate-inside-vehicle check,
de-duplication) is shared with :mod:`anpr.inference.two_stage`, so results match the reference
sequential pipeline.
"""

from __future__ import annotations

import queue
import threading
import time
from collections import Counter
from dataclasses import dataclass
from multiprocessing import shared_memory
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812

from anpr.detection.trained import Prediction
from anpr.inference.encoder_process import STOP, EncoderJob, EncoderReport, encoder_main
from anpr.inference.gpu_ops import (
    StreamWaiter,
    _normalize_,
    bilinear_crops,
    crop_batch,
    downscale,
    nv12_to_rgb,
    resize_normalize,
    to_display_bgr,
)
from anpr.inference.trt_runner import TrtEngine, TrtLane
from anpr.inference.two_stage import (
    VEHICLE_ID,
    deduplicate,
    padded_crop_box,
    plates_for_vehicle,
)
from anpr.inference.video import VideoRunStats, output_size, summarise_counts
from anpr.recognition.crops import EVAL_PAD, pad_box
from anpr.recognition.pseudo_label import EngineReading
from anpr.recognition.trt_ocr import TrtOcrEngine, TrtOcrLane

_STOP = object()


@dataclass
class PipelineConfig:
    """Settings of :class:`GpuVideoPipeline`.

    Attributes:
        lanes: Concurrent inference lanes (CUDA stream + TensorRT context each).
        decoder: ``"nvdec"`` (GPU decode, default) or ``"opencv"`` (CPU decode + pinned upload).
        vehicle_conf: Minimum car score (stage 1).
        plate_conf: Minimum plate score (stage 2).
        min_vehicle_width: Cars narrower than this (source px) are not searched for plates.
        pad: Crop padding per side as a fraction of the car box.
        max_plates_per_vehicle: Plates kept per car.
        dedup_iou: IoU above which plates from overlapping crops are merged.
        stride: Process every ``stride``-th frame.
        max_frames: Stop after this many processed frames.
        out_width: Output video width (aspect kept).
        write_video: Encode the annotated video (disable to measure pure inference throughput).
        color_matrix: YUV matrix for NV12 -> RGB (``bt709`` for HD/4K video).
        car_class_id: Car class id of the engine.
        plate_class_id: Plate class id of the engine.
        cuda_graphs: Launch the engine as captured CUDA graphs (see ``TrtLane``).
        encoder: Output video encoder: ``"nvenc"`` (GPU hardware, h264) or ``"cpu"`` (mp4v).
        plate_region: Plate format for post-processing and voting (``"GB"``, ``"IN"``,
            ``"VN"``) or None for no format rules.
        ocr_pad: Padding of the OCR crop around the plate box (as in OCR evaluation).
        track_iou: Minimum IoU to continue a car track.
        track_max_missed: Frames a car track survives without a detection.
    """

    lanes: int = 2
    decoder: str = "nvdec"
    vehicle_conf: float = 0.4
    plate_conf: float = 0.4
    min_vehicle_width: int = 300
    pad: float = 0.1
    max_plates_per_vehicle: int = 1
    dedup_iou: float = 0.5
    stride: int = 1
    max_frames: Optional[int] = None
    out_width: int = 1920
    write_video: bool = True
    color_matrix: str = "bt709"
    car_class_id: int = 0
    plate_class_id: int = 1
    cuda_graphs: bool = True
    encoder: str = "nvenc"
    plate_region: Optional[str] = "GB"
    ocr_pad: float = EVAL_PAD
    track_iou: float = 0.3
    track_max_missed: int = 30


@dataclass
class _Timers:
    decode_s: float = 0.0


def snap_even(box: Tuple[int, int, int, int], width: int, height: int) -> Tuple[int, ...]:
    """Grow an integer box to even coordinates (exact in fp16 up to 4096 px; frame sizes even)."""
    x1, y1, x2, y2 = box
    return (x1 - x1 % 2, y1 - y1 % 2, min(width, x2 + x2 % 2), min(height, y2 + y2 % 2))


def select_crops(
    stage1: List[Prediction], config: PipelineConfig, width: int, height: int
) -> Tuple[List[Prediction], List[Prediction], List[Tuple[int, ...]]]:
    """Stage-1 predictions -> ``(cars, searchable cars, even-snapped padded crop boxes)``."""
    cars = [
        Prediction(VEHICLE_ID, p.score, p.box) for p in stage1 if p.class_id == config.car_class_id
    ]
    searchable = [c for c in cars if c.box[2] - c.box[0] >= config.min_vehicle_width]
    crops = [
        snap_even(padded_crop_box(c.box, config.pad, width, height), width, height)
        for c in searchable
    ]
    return cars, searchable, crops


def collect_plates(
    searchable: List[Prediction],
    crops: List[Tuple[int, ...]],
    crop_predictions: List[List[Prediction]],
    config: PipelineConfig,
) -> List[Prediction]:
    """Map per-crop plate predictions to the frame, keep each car's own plate, de-duplicate."""
    plates: List[Prediction] = []
    for car, (x1, y1, _, _), preds in zip(searchable, crops, crop_predictions):
        plates += plates_for_vehicle(
            preds,
            (x1, y1),
            car.box,
            config.plate_class_id,
            config.plate_conf,
            config.max_plates_per_vehicle,
        )
    return deduplicate(plates, config.dedup_iou)


def plate_rois(
    plates: List[Prediction], width: int, height: int, pad: float
) -> List[Tuple[int, int, int, int]]:
    """Integer OCR crop boxes: each plate box grown by ``pad`` and clipped to the frame."""
    return [pad_box(p.box, pad, width, height) for p in plates]


def fill_ocr_input(frame_half: torch.Tensor, rois: torch.Tensor, out: torch.Tensor) -> None:
    """Cut and resize ``len(rois)`` plate crops into ``out[:n]`` in the recogniser's format.

    Reproduces the training/evaluation preprocessing of each crop (``cv2.resize`` with
    ``INTER_LINEAR`` of the integer crop, rounded to ``uint8``, then
    :func:`anpr.recognition.data.to_input`'s mapping of RGB [0, 255] to [-1, 1]); see
    :func:`anpr.inference.gpu_ops.bilinear_crops` for the sampling.

    Args:
        frame_half: ``(1, 3, H, W)`` fp16 RGB frame.
        rois: ``(n, 5)`` float32 ``(0, x1, y1, x2, y2)`` boxes on the GPU.
        out: Recogniser input buffer ``(max_batch, 3, h, w)``.
    """
    dst = bilinear_crops(frame_half[0], rois[:, 1:], tuple(out.shape[-2:]), out)
    dst.round_().div_(127.5).sub_(1.0)


def read_plates_eager(
    ocr: TrtOcrLane, frame: torch.Tensor, rois: List[Tuple[int, ...]]
) -> List[EngineReading]:
    """Reference (non-graph) OCR of plate crops of a GPU ``uint8`` frame on ``ocr.stream``."""
    readings: List[EngineReading] = []
    mb = ocr.meta.max_batch
    for start in range(0, len(rois), mb):
        chunk = rois[start : start + mb]
        with torch.cuda.stream(ocr.stream):
            boxes = torch.tensor([(0, *b) for b in chunk], dtype=torch.float32, device=ocr.device)
            fill_ocr_input(frame[None].half(), boxes, ocr.input)
            ocr.enqueue(len(chunk))
        ocr.stream.synchronize()
        readings += ocr.decode(len(chunk))
    return readings


def frame_detections(
    lane: TrtLane,
    frame: torch.Tensor,
    config: PipelineConfig,
) -> Tuple[List[Prediction], List[Prediction]]:
    """Reference (eager, non-graph) two-pass detection on one GPU frame (on ``lane.stream``).

    Kept for ``cuda_graphs=False`` and as the parity reference for :class:`FusedLane`.

    Args:
        lane: TensorRT lane (its stream must already wait for the frame to be ready).
        frame: ``uint8`` RGB frame ``(3, H, W)`` on the GPU.
        config: Pipeline settings.

    Returns:
        ``(cars, plates)`` as :class:`Prediction` lists in frame pixel coordinates, using the
        output ids :data:`VEHICLE_ID` / :data:`PLATE_ID`.
    """
    meta = lane.meta
    _, h, w = frame.shape
    with torch.cuda.stream(lane.stream):
        lane.input[0] = resize_normalize(frame, meta.input_hw, meta.mean, meta.std)[0]
    lane.infer_async(1)
    cars, searchable, crops = select_crops(
        lane.fetch([(w, h)], config.vehicle_conf)[0], config, w, h
    )
    crop_preds: List[List[Prediction]] = []
    for start in range(0, len(crops), meta.max_batch):
        chunk = crops[start : start + meta.max_batch]
        with torch.cuda.stream(lane.stream):
            crop_batch(frame, chunk, meta.input_hw, out=lane.input, mean=meta.mean, std=meta.std)
        lane.infer_async(len(chunk))
        crop_preds += lane.fetch(
            [(x2 - x1, y2 - y1) for x1, y1, x2, y2 in chunk], config.plate_conf
        )
    return cars, collect_plates(searchable, crops, crop_preds, config)


class FusedLane:
    """Per-lane CUDA graphs that fuse each stage's GPU work into a single launch.

    On Windows (WDDM) every individual kernel launch after a host sync is submitted lazily, so
    a stage made of dozens of small kernels leaves the GPU idle while it waits for the CPU
    (measured: preprocessing 1.2 ms of GPU work took 6-16 ms of wall time). Capturing each stage
    as one graph removes those gaps:

    * ``stage1[slot]`` (one per frame-ring slot, because a graph replays fixed addresses):
      uint8 frame -> fp16 copy kept for stage 2, bilinear resize, normalisation, TensorRT
      batch 1, D2H copy of the outputs to pinned memory;
    * ``stage2[b]`` (one per batch size): H2D copy of the crop boxes from a pinned buffer,
      :func:`~anpr.inference.gpu_ops.bilinear_crops` cutting *all* crops at once (same
      sampling positions as the per-crop resize), normalisation, TensorRT batch ``b``, D2H copy;
    * ``ocr[b]`` (one per batch size, if an OCR engine is given): H2D copy of the plate crop
      boxes, all plates cut to the recogniser input (``bilinear_crops``), [-1, 1] scaling, OCR
      TensorRT batch ``b``, D2H copy of the logits;
    * ``display``: antialiased downscale of the frame for the output video.

    Graphs of one lane share a memory pool and TensorRT scratch memory; that is safe because a
    lane replays them sequentially on its own stream.

    Args:
        lane: TensorRT lane providing the stream, buffers and per-batch-size contexts.
        ring: GPU frame ring (``uint8`` ``(3, H, W)`` tensors) the stage-1 graphs read from.
        display_size: ``(width, height)`` of the output video, or None to skip the display graph.
        ocr: Plate recogniser engine, or None to skip OCR.
    """

    def __init__(
        self,
        lane: TrtLane,
        ring: List[torch.Tensor],
        display_size: Optional[Tuple[int, int]],
        ocr: Optional[TrtOcrEngine] = None,
    ) -> None:
        meta = lane.meta
        self.lane = lane
        self.meta = meta
        _, h, w = ring[0].shape
        dev = lane.device
        self.frame_half = torch.empty((1, 3, h, w), dtype=torch.float16, device=dev)
        self.rois_host = torch.zeros((meta.max_batch, 5), dtype=torch.float32).pin_memory()
        self.rois_dev = torch.zeros((meta.max_batch, 5), dtype=torch.float32, device=dev)
        self.display = (
            torch.empty((display_size[1], display_size[0], 3), dtype=torch.uint8, device=dev)
            if display_size
            else None
        )
        self._display_size = display_size
        self._pool = torch.cuda.graph_pool_handle()
        self.stage1 = [self._capture(lambda f=f: self._stage1_body(f)) for f in ring]
        self.stage2 = {
            b: self._capture(lambda b=b: self._stage2_body(b))
            for b in range(1, meta.max_batch + 1)
        }
        self.display_graph = self._capture(self._display_body) if display_size else None
        self.ocr: Optional[TrtOcrLane] = None
        self.ocr_graphs = {}
        if ocr is not None:
            self.ocr = ocr.create_lane(dev, stream=lane.stream)
            n = ocr.meta.max_batch
            self.ocr_rois_host = torch.zeros((n, 5), dtype=torch.float32).pin_memory()
            self.ocr_rois_dev = torch.zeros((n, 5), dtype=torch.float32, device=dev)
            self.ocr_graphs = {
                b: self._capture(lambda b=b: self._ocr_body(b)) for b in range(1, n + 1)
            }

    # -- graph bodies (run once eagerly as warm-up, then captured) --------------------------
    def _run_engine(self, batch: int) -> None:
        lane = self.lane
        if not lane.contexts[batch].execute_async_v3(lane.stream.cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        lane.boxes_host[:batch].copy_(lane.boxes[:batch], non_blocking=True)
        lane.logits_host[:batch].copy_(lane.logits[:batch], non_blocking=True)

    def _stage1_body(self, frame: torch.Tensor) -> None:
        self.frame_half[0].copy_(frame)
        x = F.interpolate(
            self.frame_half, size=self.meta.input_hw, mode="bilinear", align_corners=False
        )
        inp = self.lane.input[:1]
        inp.copy_(x)
        _normalize_(inp, self.meta.mean, self.meta.std)
        self._run_engine(1)

    def _stage2_body(self, batch: int) -> None:
        self.rois_dev[:batch].copy_(self.rois_host[:batch], non_blocking=True)
        inp = bilinear_crops(
            self.frame_half[0], self.rois_dev[:batch, 1:], self.meta.input_hw, self.lane.input
        )
        _normalize_(inp, self.meta.mean, self.meta.std)
        self._run_engine(batch)

    def _ocr_body(self, batch: int) -> None:
        self.ocr_rois_dev[:batch].copy_(self.ocr_rois_host[:batch], non_blocking=True)
        fill_ocr_input(self.frame_half, self.ocr_rois_dev[:batch], self.ocr.input)
        self.ocr.enqueue(batch)

    def _display_body(self) -> None:
        w, h = self._display_size
        x = downscale(self.frame_half, h, w)
        self.display.copy_(x[0].round().clamp(0, 255).flip(0).permute(1, 2, 0))

    def _capture(self, body) -> torch.cuda.CUDAGraph:
        stream = self.lane.stream
        with torch.cuda.stream(stream):
            body()  # warm-up: lazy TensorRT / kernel initialisation is not capturable
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(
            graph, pool=self._pool, stream=stream, capture_error_mode="thread_local"
        ):
            body()
        stream.synchronize()
        return graph

    # -- per-frame API -----------------------------------------------------------------------
    def detect(
        self, slot: int, frame_size: Tuple[int, int], config: PipelineConfig, display_out=None
    ) -> Tuple[List[Prediction], List[Prediction]]:
        """Run both passes on ring slot ``slot`` (the lane stream must wait for the frame).

        Args:
            slot: Frame-ring slot holding the frame.
            frame_size: ``(width, height)`` of the frame.
            config: Pipeline settings.
            display_out: Optional pinned ``uint8`` buffer that receives the display frame.

        Returns:
            ``(cars, plates)`` in frame coordinates. On return the ring slot is no longer read.
        """
        lane, stream = self.lane, self.lane.stream
        w, h = frame_size
        with torch.cuda.stream(stream):
            self.stage1[slot].replay()
            if display_out is not None and self.display_graph is not None:
                self.display_graph.replay()  # overlaps with the host-side stage-1 decoding
                display_out.copy_(self.display, non_blocking=True)
        cars, searchable, crops = select_crops(
            lane.fetch([(w, h)], config.vehicle_conf)[0], config, w, h
        )
        crop_preds: List[List[Prediction]] = []
        for start in range(0, len(crops), self.meta.max_batch):
            chunk = crops[start : start + self.meta.max_batch]
            rois = self.rois_host.numpy()
            for i, box in enumerate(chunk):
                rois[i] = (0, *box)
            with torch.cuda.stream(stream):
                self.stage2[len(chunk)].replay()
            crop_preds += lane.fetch(
                [(x2 - x1, y2 - y1) for x1, y1, x2, y2 in chunk], config.plate_conf
            )
        return cars, collect_plates(searchable, crops, crop_preds, config)

    def submit_plates(self, rois: List[Tuple[int, ...]]) -> None:
        """Enqueue OCR of the plate crops ``rois`` of the frame last passed through :meth:`detect`.

        Reads ``frame_half``, which stays valid until the lane's next ``detect`` call. The last
        (usually only) batch is left running: the caller's next wait on the lane stream (the
        display-frame wait) covers it, then :meth:`collect_plates` decodes it. This saves one
        host round trip per frame. Earlier batches (more than ``max_batch`` plates) are waited
        for here, because every batch reuses the same buffers.
        """
        self._readings: List[EngineReading] = []
        self._pending = 0
        if self.ocr is None or not rois:
            return
        mb = self.ocr.meta.max_batch
        for start in range(0, len(rois), mb):
            if self._pending:  # an earlier batch must finish before its buffers are reused
                self.lane.wait()
                self._readings += self.ocr.decode(self._pending)
            chunk = rois[start : start + mb]
            host = self.ocr_rois_host.numpy()
            for i, box in enumerate(chunk):
                host[i] = (0, *box)
            with torch.cuda.stream(self.lane.stream):
                self.ocr_graphs[len(chunk)].replay()
            self._pending = len(chunk)

    def collect_plates(self) -> List[EngineReading]:
        """Readings of the last :meth:`submit_plates` (call after waiting on the lane stream)."""
        readings = getattr(self, "_readings", [])
        if getattr(self, "_pending", 0):
            readings += self.ocr.decode(self._pending)
            self._pending = 0
        self._readings = []
        return readings


class GpuVideoPipeline:
    """Decode -> two-pass TensorRT -> encode, with overlapping stages (see module docstring).

    Args:
        engine_path: TensorRT engine exported by ``scripts/export_trt.py``.
        config: Pipeline settings.
        device: CUDA device.
        ocr_engine_path: Plate recogniser engine (``scripts/export_ocr_trt.py``), or None to
            run detection only.
    """

    def __init__(
        self,
        engine_path: Path,
        config: Optional[PipelineConfig] = None,
        device: str = "cuda",
        ocr_engine_path: Optional[Path] = None,
    ) -> None:
        config = config or PipelineConfig()
        self.config = config
        self.device = torch.device(device)
        self.engine = TrtEngine(engine_path)
        # Fused per-stage graphs are captured in run() (they need the frame ring), so the
        # lanes themselves only provide contexts and buffers here.
        self.lanes = [
            self.engine.create_lane(self.device, cuda_graphs=False) for _ in range(config.lanes)
        ]
        self.class_names = self.engine.meta.class_names
        self.ocr_engine = TrtOcrEngine(ocr_engine_path) if ocr_engine_path else None
        ocr = " + SVTRv2-T OCR" if self.ocr_engine else ""
        self.name = f"RF-DETR-S x2{ocr} TensorRT FP16 ({config.lanes}-lane GPU pipeline)"

    # ------------------------------------------------------------------ decode
    def _decode_nvdec(self, video: Path, ring, free_q, work_q, timers, info) -> None:
        import PyNvVideoCodec as nvc  # noqa: N813 - NVIDIA's documented alias

        cfg = self.config
        stream = torch.cuda.Stream(device=self.device)
        demux = nvc.CreateDemuxer(str(video))
        decoder = nvc.CreateDecoder(
            gpuid=self.device.index or 0,
            codec=demux.GetNvCodecId(),
            cudacontext=0,
            cudastream=stream.cuda_stream,
            usedevicememory=True,
            outputColorType=nvc.OutputColorType.RGBP,  # fused NV12 -> planar RGB on the GPU
        )
        index = seq = 0
        waiter = StreamWaiter()
        t_busy = time.perf_counter()

        def frames():
            for packet in demux:
                yield from decoder.Decode(packet)
            try:  # flush frames still buffered in the decoder
                yield from decoder.Decode(nvc.PacketData())
            except Exception:  # noqa: BLE001 - older bindings flush on the demuxer's EOS packet
                return

        try:
            for frame in frames():
                index += 1
                if (index - 1) % cfg.stride:
                    continue
                if cfg.max_frames is not None and seq >= cfg.max_frames:
                    break
                decoded = torch.from_dlpack(frame)
                timers.decode_s += time.perf_counter() - t_busy
                slot = free_q.get()  # back-pressure: wait for a free GPU ring slot
                t_busy = time.perf_counter()
                with torch.cuda.stream(stream):
                    if decoded.ndim == 3:  # planar RGB from the decoder
                        ring[slot].copy_(decoded)
                    else:  # NV12 fallback, converted by our own kernels
                        ring[slot].copy_(nv12_to_rgb(decoded, cfg.color_matrix))
                    event = torch.cuda.Event()
                    event.record(stream)
                # the decoder may reuse its output surface after this call returns
                waiter.wait(stream)
                work_q.put((seq, index - 1, slot, event))
                seq += 1
        finally:
            info["frames_decoded"] = index
            timers.decode_s += time.perf_counter() - t_busy
            for _ in self.lanes:
                work_q.put(_STOP)

    def _decode_opencv(self, video: Path, ring, free_q, work_q, timers, info) -> None:
        import cv2

        cfg = self.config
        stream = torch.cuda.Stream(device=self.device)
        cap = cv2.VideoCapture(str(video))
        _, h, w = ring[0].shape
        pinned = [torch.empty((h, w, 3), dtype=torch.uint8).pin_memory() for _ in ring]
        waiter = StreamWaiter()
        index = seq = 0
        try:
            while cfg.max_frames is None or seq < cfg.max_frames:
                t0 = time.perf_counter()
                index += 1
                if (index - 1) % cfg.stride:
                    if not cap.grab():
                        break
                    timers.decode_s += time.perf_counter() - t0
                    continue
                slot = free_q.get()
                t0 = time.perf_counter()
                ok, _ = cap.read(pinned[slot].numpy())  # decode straight into pinned memory
                if not ok:
                    free_q.put(slot)
                    break
                with torch.cuda.stream(stream):
                    gpu = pinned[slot].to(self.device, non_blocking=True)
                    ring[slot].copy_(gpu.permute(2, 0, 1).flip(0))
                    event = torch.cuda.Event()
                    event.record(stream)
                waiter.wait(stream)  # pinned slot is reused by the next read of this slot
                timers.decode_s += time.perf_counter() - t0
                work_q.put((seq, index - 1, slot, event))
                seq += 1
        finally:
            info["frames_decoded"] = index
            cap.release()
            for _ in self.lanes:
                work_q.put(_STOP)

    # ------------------------------------------------------------------ lanes
    def _lane_worker(self, lane, fused, ring, free_q, work_q, slot_q, msg_q, pool, lane_ms):
        cfg = self.config
        _, h, w = ring[0].shape
        ocr_lane = (
            self.ocr_engine.create_lane(lane.device, stream=lane.stream)
            if fused is None and self.ocr_engine is not None
            else None
        )
        while True:
            item = work_q.get()
            if item is _STOP:
                msg_q.put(STOP)
                return
            seq, frame_index, slot, event = item
            t0 = time.perf_counter()
            lane.stream.wait_event(event)
            display_slot = slot_q.get() if pool is not None else None
            display_out = pool.tensors[display_slot] if display_slot is not None else None
            if fused is not None:
                cars, plates = fused.detect(slot, (w, h), cfg, display_out)
                free_q.put(slot)  # stage 1 has finished reading the ring slot
                fused.submit_plates(plate_rois(plates, w, h, cfg.ocr_pad))
            else:
                frame = ring[slot]
                cars, plates = frame_detections(lane, frame, cfg)
                readings = (
                    read_plates_eager(ocr_lane, frame, plate_rois(plates, w, h, cfg.ocr_pad))
                    if ocr_lane is not None
                    else []
                )
                if display_out is not None:
                    dh, dw = display_out.shape[:2]
                    with torch.cuda.stream(lane.stream):
                        display_out.copy_(to_display_bgr(frame, dw, dh), non_blocking=True)
                lane.wait()
                free_q.put(slot)
            lane.wait()  # the display frame has landed in shared memory (and OCR is done)
            if fused is not None:
                readings = fused.collect_plates()
            plate_msgs = [(*p.box, p.score) for p in plates]
            if readings:
                plate_msgs = [(*m, r.text, r.conf) for m, r in zip(plate_msgs, readings)]
            ms = (time.perf_counter() - t0) * 1000
            lane_ms.append(ms)
            msg_q.put(
                (
                    seq,
                    frame_index,
                    display_slot,
                    [(*c.box, c.score) for c in cars],
                    plate_msgs,
                    ms,
                )
            )

    # ------------------------------------------------------------------ run
    def run(self, video: Path, out_path: Path, n_samples: int = 6) -> VideoRunStats:
        """Process ``video`` and write the annotated copy, per-frame JSONL and statistics.

        Args:
            video: Input video file.
            out_path: Output ``.mp4`` (detections go to the same stem with ``.jsonl``).
            n_samples: Annotated frames saved as JPG.

        Returns:
            Run statistics (``wall_fps`` is the end-to-end throughput).
        """
        import multiprocessing as mp

        import cv2

        cfg = self.config
        cap = cv2.VideoCapture(str(video))
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        planned = (total + cfg.stride - 1) // cfg.stride
        if cfg.max_frames:
            planned = min(planned, cfg.max_frames)
        size = output_size(src_w, src_h, cfg.out_width)

        n_ring = len(self.lanes) + 2
        ring = [
            torch.empty((3, src_h, src_w), dtype=torch.uint8, device=self.device)
            for _ in range(n_ring)
        ]
        free_q: queue.Queue = queue.Queue()
        for i in range(n_ring):
            free_q.put(i)
        work_q: queue.Queue = queue.Queue(maxsize=n_ring)
        fused_lanes = [
            FusedLane(lane, ring, size if cfg.write_video else None, self.ocr_engine)
            if cfg.cuda_graphs
            else None
            for lane in self.lanes
        ]

        # Encoder process + shared-memory display slots (pinned for direct GPU copies).
        ctx = mp.get_context("spawn")
        pool = (
            SharedFramePool(len(self.lanes) + 4, (size[1], size[0], 3))
            if cfg.write_video
            else None
        )
        slot_q, msg_q, report_q = ctx.Queue(), ctx.Queue(), ctx.Queue()
        if pool is not None:
            for i in range(len(pool.tensors)):
                slot_q.put(i)
        job = EncoderJob(
            shm_names=pool.names if pool is not None else [],
            frame_shape=(size[1], size[0], 3),
            out_path=str(out_path),
            fps=fps / cfg.stride,
            write_video=cfg.write_video,
            producers=len(self.lanes),
            scale=(size[0] / src_w, size[1] / src_h),
            title=self.name,
            encoder=cfg.encoder,
            sample_seqs=np.linspace(0, max(planned - 1, 0), n_samples).astype(int).tolist()
            if n_samples
            else [],
            sample_dir=str(out_path.parent / f"{out_path.stem}_samples"),
            plate_region=cfg.plate_region,
            track_iou=cfg.track_iou,
            track_max_missed=cfg.track_max_missed,
        )
        encoder = ctx.Process(target=encoder_main, args=(job, msg_q, slot_q, report_q))
        encoder.start()
        if report_q.get() != "READY":
            raise RuntimeError("encoder process failed to start")

        timers, info, lane_ms = _Timers(), {}, []
        decode = self._decode_nvdec if cfg.decoder == "nvdec" else self._decode_opencv
        threads = [
            threading.Thread(target=decode, args=(video, ring, free_q, work_q, timers, info))
        ] + [
            threading.Thread(
                target=self._lane_worker,
                args=(lane, fused, ring, free_q, work_q, slot_q, msg_q, pool, lane_ms),
            )
            for lane, fused in zip(self.lanes, fused_lanes)
        ]
        sampler = _GpuUtilSampler(self.device)
        torch.cuda.synchronize(self.device)
        t_start = time.perf_counter()
        sampler.start()
        try:
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            report: EncoderReport = report_q.get()  # encoder has written every frame
            wall = time.perf_counter() - t_start
        finally:
            sampler.stop()
            encoder.join(timeout=60)
            if pool is not None:
                pool.close()
        if report.error:
            raise RuntimeError(f"encoder process failed: {report.error}")

        frames = report.frames
        lat = lane_ms[5:] or lane_ms or [0.0]
        stats = VideoRunStats(
            model=self.name,
            video=str(video),
            output=str(out_path),
            frames=frames,
            input_size=[src_w, src_h],
            output_size=list(size),
            fps_source=fps,
            latency_ms_mean=round(float(np.mean(lat)), 2),
            latency_ms_p95=round(float(np.percentile(lat, 95)), 2),
            sample_frames=report.samples,
            wall_fps=round(frames / max(wall, 1e-9), 2),
            gpu_util_mean=sampler.mean(),
            pipeline=f"{cfg.decoder} + {cfg.lanes} lane(s)"
            + (" + CUDA graphs" if cfg.cuda_graphs else "")
            + f" + {cfg.encoder if cfg.write_video else 'no'} encoder process",
            stage_ms={
                "decode_per_frame": round(timers.decode_s * 1000 / max(frames, 1), 2),
                "encoder_per_frame": round(report.busy_s * 1000 / max(frames, 1), 2),
                "wall_per_frame": round(wall * 1000 / max(frames, 1), 2),
            },
        )
        stats.ocr = report.ocr
        stats.detections_per_frame, stats.frames_with_detection = summarise_counts(
            [Counter(c) for c in report.counts], ("car", "plate")
        )
        return stats


class SharedFramePool:
    """Shared-memory frame slots, registered as CUDA pinned memory.

    The GPU copies display frames straight into these slots (asynchronous DMA, because the
    memory is page-locked) and the encoder process reads them by name without another copy.

    Args:
        n: Number of slots.
        shape: ``(height, width, 3)`` of a frame.
    """

    def __init__(self, n: int, shape: Tuple[int, int, int]) -> None:
        nbytes = int(np.prod(shape))
        self._nbytes = nbytes
        self.shms = [shared_memory.SharedMemory(create=True, size=nbytes) for _ in range(n)]
        self.tensors: List[torch.Tensor] = []
        cudart = torch.cuda.cudart()
        for shm in self.shms:
            t = torch.frombuffer(shm.buf, dtype=torch.uint8).view(shape)
            err = cudart.cudaHostRegister(t.data_ptr(), nbytes, 0)
            if int(err) != 0:
                self.close()
                raise RuntimeError(f"cudaHostRegister failed: {err}")
            self.tensors.append(t)

    @property
    def names(self) -> List[str]:
        """Shared-memory block names (for the encoder process to attach)."""
        return [s.name for s in self.shms]

    def close(self) -> None:
        """Unregister, close and unlink every slot."""
        import gc

        cudart = torch.cuda.cudart()
        for t in self.tensors:
            cudart.cudaHostUnregister(t.data_ptr())
        self.tensors.clear()
        gc.collect()  # drop buffer exports before closing the shared memory
        for shm in self.shms:
            shm.close()
            shm.unlink()
        self.shms.clear()


class _GpuUtilSampler:
    """Background sampler of GPU utilisation (NVML via ``torch.cuda.utilization``)."""

    def __init__(self, device: torch.device, period_s: float = 0.1) -> None:
        self.device = device
        self.period_s = period_s
        self.samples: List[int] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.samples.append(int(torch.cuda.utilization(self.device)))
            except Exception:  # NVML unavailable: report no utilisation
                return
            self._stop.wait(self.period_s)

    def start(self) -> None:
        """Start sampling."""
        self._thread.start()

    def stop(self) -> None:
        """Stop sampling."""
        self._stop.set()
        self._thread.join()

    def mean(self) -> Optional[float]:
        """Mean utilisation in percent, or None without samples."""
        return round(float(np.mean(self.samples)), 1) if self.samples else None
