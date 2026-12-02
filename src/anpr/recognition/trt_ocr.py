"""TensorRT runtime for the exported plate recogniser (SVTRv2-T / CRNN, CTC output).

The engine maps a batch of ``(B, 3, 32, 128)`` crops (RGB in [-1, 1], see
:func:`anpr.recognition.data.to_input`) to per-column logits ``(B, T, classes)``; decoding is
the same greedy CTC as the PyTorch model, so the two paths are directly comparable.

Two consumers:

* :class:`TrtRecognizer`: a :class:`~anpr.recognition.engines.PlateRecognizer` on numpy crops
  (CPU resize, used by ``scripts/evaluate_ocr.py`` to score the engine on the test set);
* :class:`TrtOcrLane`: preallocated GPU buffers and one execution context per batch size,
  enqueued on a caller's stream. The video pipeline fills :attr:`TrtOcrLane.input` with
  ``roi_align`` crops of the frame already on the GPU and captures the whole OCR stage as one
  CUDA graph per batch size (see :class:`anpr.inference.gpu_pipeline.FusedLane`).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import torch

from anpr.recognition.codec import ctc_greedy_decode
from anpr.recognition.data import to_input
from anpr.recognition.pseudo_label import EngineReading

_TRT_TO_TORCH = {"FLOAT": torch.float32, "HALF": torch.float16, "INT32": torch.int32}


@dataclass(frozen=True)
class OcrEngineMeta:
    """Inference contract of an exported recogniser (``<engine>.json`` sidecar)."""

    input_name: str
    output_name: str
    input_hw: Tuple[int, int]
    max_batch: int
    charset: str
    display_name: str

    @classmethod
    def from_sidecar(cls, engine_path: Path) -> OcrEngineMeta:
        """Read the metadata written next to the engine by ``scripts/export_ocr_trt.py``."""
        meta = json.loads(Path(f"{engine_path}.json").read_text(encoding="utf-8"))
        return cls(
            input_name=meta["input_name"],
            output_name=meta["output_name"],
            input_hw=tuple(meta["input_hw"]),
            max_batch=int(meta["max_batch"]),
            charset=meta["charset"],
            display_name=meta["display_name"],
        )


class TrtOcrEngine:
    """A deserialised recogniser engine plus its metadata (shared by all lanes)."""

    def __init__(self, path: Path) -> None:
        import tensorrt as trt

        self.path = Path(path)
        self.meta = OcrEngineMeta.from_sidecar(self.path)
        self._logger = trt.Logger(trt.Logger.ERROR)
        self._runtime = trt.Runtime(self._logger)
        self.engine = self._runtime.deserialize_cuda_engine(self.path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Could not deserialise {self.path} (GPU or TensorRT mismatch?)")
        m = self.meta
        self.input_dtype = _TRT_TO_TORCH[self.engine.get_tensor_dtype(m.input_name).name]
        self.output_dtype = _TRT_TO_TORCH[self.engine.get_tensor_dtype(m.output_name).name]
        _, steps, classes = self.engine.get_tensor_shape(m.output_name)
        self.output_steps, self.num_classes = int(steps), int(classes)

    def create_lane(
        self, device: torch.device | str = "cuda", stream: torch.cuda.Stream | None = None
    ) -> TrtOcrLane:
        """Create a lane (buffers + per-batch contexts) on ``stream`` (default: a new one)."""
        return TrtOcrLane(self, torch.device(device), stream)


class TrtOcrLane:
    """Preallocated I/O buffers and one fixed-shape execution context per batch size.

    One context per batch size lets a caller capture each ``execute_async_v3`` in a CUDA graph
    (TensorRT forbids changing a context's input shape between graph replays). The contexts
    share one scratch block, which is safe because a lane runs them sequentially on one stream.

    Args:
        engine: Shared engine.
        device: CUDA device.
        stream: Stream to enqueue on (e.g. the detection lane's stream, so OCR follows the
            plate detection of the same frame without cross-stream synchronisation).
    """

    def __init__(
        self, engine: TrtOcrEngine, device: torch.device, stream: torch.cuda.Stream | None = None
    ) -> None:
        import tensorrt as trt

        m = engine.meta
        self.engine = engine
        self.meta = m
        self.device = device
        self.stream = stream or torch.cuda.Stream(device=device)
        h, w = m.input_hw
        mb = m.max_batch
        self.input = torch.zeros((mb, 3, h, w), dtype=engine.input_dtype, device=device)
        self.output = torch.empty(
            (mb, engine.output_steps, engine.num_classes), dtype=engine.output_dtype, device=device
        )
        self.output_host = torch.empty(self.output.shape, dtype=self.output.dtype).pin_memory()
        size = engine.engine.device_memory_size_v2
        self._scratch = torch.empty(max(size, 1), dtype=torch.uint8, device=device)
        self.contexts = {}
        for batch in range(1, mb + 1):
            ctx = engine.engine.create_execution_context(
                trt.ExecutionContextAllocationStrategy.USER_MANAGED
            )
            ctx.set_device_memory(self._scratch.data_ptr(), size)
            ctx.set_input_shape(m.input_name, (batch, 3, h, w))
            ctx.set_tensor_address(m.input_name, self.input.data_ptr())
            ctx.set_tensor_address(m.output_name, self.output.data_ptr())
            self.contexts[batch] = ctx

    def enqueue(self, batch: int) -> None:
        """Run the engine on ``input[:batch]`` and copy the logits to the pinned mirror.

        Must be called with :attr:`stream` current (it is capturable in a CUDA graph).
        """
        if not 1 <= batch <= self.meta.max_batch:
            raise ValueError(f"batch {batch} outside engine profile 1..{self.meta.max_batch}")
        if not self.contexts[batch].execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        self.output_host[:batch].copy_(self.output[:batch], non_blocking=True)

    def decode(self, batch: int) -> List[EngineReading]:
        """Greedy-CTC decode the pinned logits of the last ``batch`` (after a stream sync)."""
        logits = self.output_host[:batch].float().numpy()
        return [EngineReading(t, c) for t, c in ctc_greedy_decode(logits, self.meta.charset)]


class TrtRecognizer:
    """:class:`~anpr.recognition.engines.PlateRecognizer` backed by a TensorRT engine.

    Args:
        engine_path: Engine written by ``scripts/export_ocr_trt.py``.
        device: CUDA device.
    """

    def __init__(self, engine_path: Path, device: str = "cuda") -> None:
        self.engine = TrtOcrEngine(engine_path)
        self.lane = self.engine.create_lane(device)
        self.meta = self.engine.meta
        self.name = f"{self.meta.display_name} TensorRT FP16"

    def recognize(self, crops: Sequence[np.ndarray]) -> List[EngineReading]:
        """Read BGR crops (CPU resize, as in evaluation), ``max_batch`` per engine call."""
        out: List[EngineReading] = []
        lane = self.lane
        for start in range(0, len(crops), self.meta.max_batch):
            chunk = crops[start : start + self.meta.max_batch]
            x = torch.from_numpy(np.stack([to_input(c, self.meta.input_hw) for c in chunk]))
            with torch.cuda.stream(lane.stream):
                lane.input[: len(chunk)].copy_(x.to(lane.device, non_blocking=True))
                lane.enqueue(len(chunk))
            lane.stream.synchronize()
            out += lane.decode(len(chunk))
        return out

    def benchmark(self, crops: Sequence[np.ndarray], batch: int, repeats: int = 50) -> float:
        """Mean milliseconds per crop for the engine alone (inputs already on the GPU)."""
        batch = min(batch, self.meta.max_batch)
        self.recognize(list(crops[:batch]))
        lane = self.lane
        lane.stream.synchronize()
        t0 = time.perf_counter()
        with torch.cuda.stream(lane.stream):
            for _ in range(repeats):
                lane.enqueue(batch)
        lane.stream.synchronize()
        return 1000 * (time.perf_counter() - t0) / (repeats * batch)
