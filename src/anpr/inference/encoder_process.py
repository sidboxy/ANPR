"""Out-of-process annotation + video encoding for the GPU pipeline.

Why a separate process, and why NVENC:

* Drawing and encoding in the inference process made them compete for Python's GIL with the
  threads that feed the GPU.
* On this laptop the CPU is throttled to ~33% of its base performance while the GPU runs
  TensorRT (shared power budget, measured with the Windows processor-performance counter), so
  any CPU-heavy stage collapses under load: the CPU MPEG-4 encoder went from 8-15 ms/frame
  standalone to 77-350 ms/frame during inference.
* NVENC is a dedicated hardware encoder on the GPU: ~2 ms of host time per 1080p frame and it
  does not use the CUDA cores that run inference.

Data path per frame: the inference process copies the display frame from the GPU straight into
a shared-memory slot (registered as pinned memory there). This process draws the boxes in place
(cheap OpenCV calls), uploads the slot with one asynchronous copy (it registers the same shared
memory as pinned in *its* CUDA context), and hands it to NVENC; packets are muxed to MP4. The
CPU MPEG-4 encoder remains as a fallback (``encoder="cpu"``).

Plate reading per car also happens here, because this is the one place that sees frames in
order: cars are tracked across frames (:class:`anpr.tracking.iou_tracker.IouTracker`), every
plate reading is credited to the car that contains the plate, and each track votes over its
readings (:mod:`anpr.tracking.plate_tracker`). The video shows the track id and the voted
plate; ``<out>_tracks.csv`` lists one row per car track and ``<out>_plates.csv`` one row per
distinct plate.

This module must not import torch at module level: it is the spawn target of the encoder
process and the CPU fallback should not need CUDA.
"""

from __future__ import annotations

import heapq
import json
import time
from dataclasses import dataclass, field
from multiprocessing import shared_memory
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

#: Message telling the encoder that one producer lane has finished.
STOP = "STOP"


@dataclass
class EncoderJob:
    """Static settings of an encoder process (picklable)."""

    shm_names: List[str]
    frame_shape: Tuple[int, int, int]
    out_path: str
    fps: float
    write_video: bool
    producers: int
    scale: Tuple[float, float]
    title: str
    encoder: str = "nvenc"  # "nvenc" (GPU hardware encoder, h264) or "cpu" (OpenCV mp4v)
    sample_seqs: List[int] = field(default_factory=list)
    sample_dir: Optional[str] = None
    plate_region: Optional[str] = None
    track_iou: float = 0.3
    track_max_missed: int = 30
    min_support: int = 2  # readings of the voted text before the video shows it as final


@dataclass
class EncoderReport:
    """What the encoder process sends back when it finishes."""

    frames: int = 0
    counts: List[Dict[str, int]] = field(default_factory=list)
    samples: List[str] = field(default_factory=list)
    busy_s: float = 0.0
    encoder: str = ""
    error: Optional[str] = None
    ocr: Dict[str, object] = field(default_factory=dict)


class _CpuWriter:
    """OpenCV MPEG-4 writer (fallback)."""

    def __init__(self, path: str, fps: float, size: Tuple[int, int]) -> None:
        import cv2

        self._w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    def write(self, bgr: np.ndarray) -> None:
        self._w.write(bgr)

    def close(self) -> None:
        self._w.release()


class _NvencWriter:
    """NVENC h264 encoder + MP4 muxer fed from pinned shared-memory BGR frames.

    NVENC's ``ARGB`` input format is packed A8R8G8B8, i.e. bytes B, G, R, A in memory, so a BGR
    frame only needs an alpha channel appended (done on the GPU).
    """

    def __init__(
        self, path: str, fps: float, size: Tuple[int, int], frames: Sequence[np.ndarray]
    ) -> None:
        import PyNvVideoCodec as nvc  # noqa: N813 - NVIDIA's documented alias
        import torch

        w, h = size
        self._torch = torch
        self.stream = torch.cuda.Stream()
        self.bgra = torch.full((h, w, 4), 255, dtype=torch.uint8, device="cuda")
        self.event = torch.cuda.Event(blocking=True)
        # Register this process's view of each shared slot as pinned memory -> async uploads.
        self._registered = []
        self.host = []
        cudart = torch.cuda.cudart()
        for f in frames:
            t = torch.from_numpy(f)
            if int(cudart.cudaHostRegister(t.data_ptr(), f.nbytes, 0)) == 0:
                self._registered.append(t.data_ptr())
            self.host.append(t)
        self.enc = nvc.CreateEncoder(
            w,
            h,
            "ARGB",
            False,
            codec="h264",
            preset="P3",
            fps=int(round(fps)),
            cudastream=self.stream.cuda_stream,
        )
        self.mux = nvc.FFmpegMuxer(path, nvc.MEDIA_FORMAT.MP4, "h264", w, h, int(round(fps)), 1)
        self.mux.SetUniformPtsIncrement(90000 // max(int(round(fps)), 1))

    def write_slot(self, slot: int) -> None:
        """Upload slot ``slot`` and encode it; returns once the slot may be reused."""
        torch = self._torch
        with torch.cuda.stream(self.stream):
            self.bgra[..., :3].copy_(self.host[slot], non_blocking=True)
        self.event.record(self.stream)
        self.event.synchronize()  # upload finished: the shared slot can be released
        self._mux(self.enc.Encode(self.bgra))

    def _mux(self, packets) -> None:
        for pkt in packets:
            self.mux.MuxVideoPacket(pkt["data"], pkt["picture_type"], pkt["timestamp"])

    def close(self) -> None:
        import gc

        self._mux(self.enc.EndEncode())
        self.mux.Finalize()
        del self.mux, self.enc
        gc.collect()  # the MP4 trailer is written when the muxer is destroyed
        cudart = self._torch.cuda.cudart()
        for ptr in self._registered:
            cudart.cudaHostUnregister(ptr)
        self.host.clear()


def _attach(names: Sequence[str]) -> List[shared_memory.SharedMemory]:
    return [shared_memory.SharedMemory(name=n) for n in names]


def encoder_main(job: EncoderJob, msg_q, free_q, report_q) -> None:
    """Encoder process entry point.

    Messages on ``msg_q`` are ``(seq, frame_index, slot, cars, plates, lane_ms)`` with boxes as
    ``(x1, y1, x2, y2, score)`` tuples in source-frame pixels (plates read by OCR append
    ``text, conf``), or :data:`STOP` once per producer.
    Frames are written strictly in ``seq`` order.
    """
    import cv2

    from anpr.tracking.plate_tracker import (
        PLATE_COLUMNS,
        TRACK_COLUMNS,
        PlateTracker,
        merge_by_plate,
        write_csv,
    )
    from anpr.utils.viz import draw_tracked

    report = EncoderReport(encoder=job.encoder if job.write_video else "none")
    shms = _attach(job.shm_names) if job.write_video else []
    views = [np.ndarray(job.frame_shape, np.uint8, buffer=s.buf) for s in shms]
    writer = None
    jsonl = None
    sample_seqs = set(job.sample_seqs)
    sx, sy = job.scale
    heap: List[tuple] = []
    next_seq = stopped = 0
    tracks = PlateTracker(job.plate_region, job.track_iou, job.track_max_missed, job.min_support)
    has_ocr = False
    try:
        if job.write_video:
            Path(job.out_path).parent.mkdir(parents=True, exist_ok=True)
            size = (job.frame_shape[1], job.frame_shape[0])
            if job.encoder == "nvenc":
                writer = _NvencWriter(job.out_path, job.fps, size, views)
            else:
                writer = _CpuWriter(job.out_path, job.fps, size)
        jsonl = Path(job.out_path).with_suffix(".jsonl").open("w", encoding="utf-8")
        report_q.put("READY")
        while stopped < job.producers:
            msg = msg_q.get()
            if msg == STOP:
                stopped += 1
                continue
            heapq.heappush(heap, msg)
            while heap and heap[0][0] == next_seq:
                seq, frame_index, slot, cars, plates, lane_ms = heapq.heappop(heap)
                t0 = time.perf_counter()
                report.counts.append({"car": len(cars), "plate": len(plates)})
                car_ids, owners, texts = tracks.update(frame_index, cars, plates)
                has_ocr = has_ocr or any(len(p) >= 7 for p in plates)
                jsonl.write(
                    json.dumps(
                        {
                            "frame": frame_index,
                            "cars": [
                                [round(v, 1) for v in c[:4]] + [round(c[4], 4), tid]
                                for c, tid in zip(cars, car_ids)
                            ],
                            "plates": [
                                [round(v, 1) for v in p[:4]]
                                + [round(p[4], 4)]
                                + ([p[5], round(p[6], 4)] if len(p) >= 7 else [])
                                + [tid]
                                for p, tid in zip(plates, owners)
                            ],
                        }
                    )
                    + "\n"
                )
                if writer is not None and slot is not None:

                    def scaled(b):
                        return (b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy)

                    lane_fps = 1000 / max(lane_ms, 1e-6)
                    header = f"{job.title} | frame {frame_index} | lane {lane_fps:.0f} FPS"
                    image = draw_tracked(
                        views[slot],
                        [(scaled(c), tracks.label(t)) for c, t in zip(cars, car_ids)],
                        [(scaled(p), t or "") for p, t in zip(plates, texts)],
                        header=header,
                        inplace=True,
                    )
                    if seq in sample_seqs and job.sample_dir:
                        sample = Path(job.sample_dir) / f"frame_{frame_index + 1:05d}.jpg"
                        sample.parent.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(sample), image)
                        report.samples.append(str(sample))
                    if isinstance(writer, _NvencWriter):
                        writer.write_slot(slot)
                    else:
                        writer.write(image)
                    free_q.put(slot)
                elif slot is not None:
                    free_q.put(slot)
                report.busy_s += time.perf_counter() - t0
                next_seq += 1
    except Exception as exc:  # report instead of hanging the producer
        import traceback

        report.error = f"{exc!r}\n{traceback.format_exc()}"
        report_q.put("READY")  # unblock a producer still waiting for start-up
    finally:
        report.frames = next_seq
        if jsonl is not None:
            jsonl.close()
        if has_ocr and report.error is None:
            rows = tracks.rows()
            plates = merge_by_plate(rows, job.min_support)
            out = Path(job.out_path)
            tracks_csv = out.with_name(f"{out.stem}_tracks.csv")
            plates_csv = out.with_name(f"{out.stem}_plates.csv")
            write_csv(tracks_csv, rows, TRACK_COLUMNS)
            write_csv(plates_csv, plates, PLATE_COLUMNS)
            report.ocr = {
                **tracks.summary(rows, plates),
                "tracks_csv": str(tracks_csv),
                "plates_csv": str(plates_csv),
            }
        if writer is not None:
            writer.close()
        del views
        for s in shms:
            s.close()
        report_q.put(report)
