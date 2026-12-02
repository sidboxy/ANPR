"""Direct TensorRT runtime for the exported RF-DETR engine, built for multi-stream pipelines.

Unlike ``rfdetr.RFDETRInference`` (one image in, decoded detections out, CPU preprocessing),
this runner takes an already preprocessed GPU batch and enqueues the engine on a caller-chosen
CUDA stream without synchronising, so several lanes can keep the GPU busy concurrently. Each
lane owns an execution context and preallocated input/output buffers; the engine is shared.

Output decoding follows RF-DETR's exported-model semantics (``rfdetr-*.trt.rfdetr.json``):
per-class sigmoid over ``(queries, classes)``, the final no-object slot dropped, every
query/class pair above the threshold kept (``all_logits`` policy), boxes as normalised cxcywh.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import torch

from anpr.detection.trained import Prediction

_TRT_TO_TORCH = {"FLOAT": torch.float32, "HALF": torch.float16, "INT32": torch.int32}


@dataclass(frozen=True)
class EngineMeta:
    """Inference contract of an exported RF-DETR engine (from its ``.rfdetr.json`` sidecar)."""

    input_name: str
    boxes_name: str
    logits_name: str
    input_hw: Tuple[int, int]
    max_batch: int
    class_names: Tuple[str, ...]
    mean: Tuple[float, ...]
    std: Tuple[float, ...]
    num_select: int

    @classmethod
    def from_sidecar(cls, engine_path: Path) -> EngineMeta:
        """Read the metadata JSON written next to the engine by ``RFDETR.export``."""
        sidecar = Path(f"{engine_path}.rfdetr.json")
        meta = json.loads(sidecar.read_text(encoding="utf-8"))["metadata"]
        _, _, h, w = meta["input_shape"]
        return cls(
            input_name=meta["input_name"],
            boxes_name=meta["outputs"]["pred_boxes"],
            logits_name=meta["outputs"]["pred_logits"],
            input_hw=(h, w),
            max_batch=meta["max_batch_size"],
            class_names=tuple(meta["class_names"]),
            mean=tuple(meta["means"]),
            std=tuple(meta["stds"]),
            num_select=meta["num_select"],
        )


def decode_outputs(
    boxes: np.ndarray,
    logits: np.ndarray,
    image_sizes: Sequence[Tuple[int, int]],
    num_classes: int,
    conf: float,
    num_select: int = 300,
) -> List[List[Prediction]]:
    """Decode raw RF-DETR outputs into per-image predictions in pixel coordinates.

    Args:
        boxes: ``(B, Q, 4)`` normalised ``cx, cy, w, h``.
        logits: ``(B, Q, C)`` class logits; slots ``>= num_classes`` (no-object) are ignored.
        image_sizes: ``(width, height)`` each box set is scaled to.
        num_classes: Number of real classes.
        conf: Minimum sigmoid score.
        num_select: Cap on kept query/class pairs per image (highest scores first).

    Returns:
        One list of :class:`Prediction` per image, highest score first.
    """
    scores = 1.0 / (1.0 + np.exp(-logits[..., :num_classes].astype(np.float32)))
    results = []
    for b, (w, h) in enumerate(image_sizes):
        q_idx, c_idx = np.nonzero(scores[b] > conf)
        s = scores[b][q_idx, c_idx]
        order = np.argsort(-s, kind="stable")[:num_select]
        cx, cy, bw, bh = boxes[b][q_idx[order]].T.astype(np.float64)
        xyxy = np.stack(
            ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h), axis=1
        )
        results.append(
            [
                Prediction(int(c), float(sc), tuple(map(float, bx)))
                for c, sc, bx in zip(c_idx[order], s[order], xyxy)
            ]
        )
    return results


class TrtEngine:
    """A deserialised TensorRT engine plus its RF-DETR metadata (shared by all lanes).

    Args:
        path: ``.trt`` / ``.engine`` file produced by ``scripts/export_trt.py``.
    """

    def __init__(self, path: Path) -> None:
        import tensorrt as trt

        self.path = Path(path)
        self.meta = EngineMeta.from_sidecar(self.path)
        self._logger = trt.Logger(trt.Logger.ERROR)
        self._runtime = trt.Runtime(self._logger)
        self.engine = self._runtime.deserialize_cuda_engine(self.path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Could not deserialise {self.path} (GPU or TensorRT mismatch?)")
        self.dtypes = {
            n: _TRT_TO_TORCH[self.engine.get_tensor_dtype(n).name]
            for n in (self.meta.input_name, self.meta.boxes_name, self.meta.logits_name)
        }

    def create_lane(
        self, device: torch.device | str = "cuda", cuda_graphs: bool = True
    ) -> TrtLane:
        """Create a lane: CUDA stream, buffers and per-batch-size contexts (CUDA graphs)."""
        return TrtLane(self, torch.device(device), cuda_graphs)


class TrtLane:
    """One CUDA stream + preallocated I/O buffers + one execution context per batch size.

    **Why one context per batch size, captured as CUDA graphs.** On Windows (WDDM driver) a
    TensorRT enqueue of this transformer is hundreds of small kernel launches; the driver's
    command queue fills and ``execute_async_v3`` blocks the CPU for the whole inference, so the
    call is effectively synchronous and lanes cannot overlap. Replaying a captured CUDA graph is
    a single launch: it returns in ~0.1 ms and also removes per-kernel launch gaps on the GPU
    (batch 1: 15.1 -> 9.8 ms on an RTX 2050). TensorRT forbids changing a context's input shape
    between graph replays, so each batch size 1..max gets its own context with a fixed shape.
    All contexts of a lane share one scratch-memory block, which is safe because a lane runs
    them sequentially on its single stream.

    Use a lane from one thread; run several lanes (one per thread) to overlap work.

    Args:
        engine: Shared engine.
        device: CUDA device.
        cuda_graphs: Capture graphs (default). False uses plain ``execute_async_v3`` calls.
    """

    def __init__(self, engine: TrtEngine, device: torch.device, cuda_graphs: bool = True) -> None:
        import tensorrt as trt

        meta = engine.meta
        self.engine = engine
        self.meta = meta
        self.device = device
        self.stream = torch.cuda.Stream(device=device)
        self._waiter = None  # created lazily on the lane's device
        self.cuda_graphs = cuda_graphs
        h, w = meta.input_hw
        n_queries, n_logits = self._output_dims()
        mb = meta.max_batch
        self.input = torch.zeros(
            (mb, 3, h, w), dtype=engine.dtypes[meta.input_name], device=device
        )
        self.boxes = torch.empty(
            (mb, n_queries, 4), dtype=engine.dtypes[meta.boxes_name], device=device
        )
        self.logits = torch.empty(
            (mb, n_queries, n_logits), dtype=engine.dtypes[meta.logits_name], device=device
        )
        # Pinned host mirrors: small D2H copies that do not block other streams.
        self.boxes_host = torch.empty(self.boxes.shape, dtype=self.boxes.dtype).pin_memory()
        self.logits_host = torch.empty(self.logits.shape, dtype=self.logits.dtype).pin_memory()

        size = engine.engine.device_memory_size_v2
        self._scratch = torch.empty(size, dtype=torch.uint8, device=device)
        self.contexts = {}
        self.graphs = {}
        for batch in range(1, mb + 1):
            ctx = engine.engine.create_execution_context(
                trt.ExecutionContextAllocationStrategy.USER_MANAGED
            )
            ctx.set_device_memory(self._scratch.data_ptr(), size)
            ctx.set_input_shape(meta.input_name, (batch, 3, h, w))
            ctx.set_tensor_address(meta.input_name, self.input.data_ptr())
            ctx.set_tensor_address(meta.boxes_name, self.boxes.data_ptr())
            ctx.set_tensor_address(meta.logits_name, self.logits.data_ptr())
            self.contexts[batch] = ctx
            if cuda_graphs:
                self.graphs[batch] = self._capture(ctx)

    def _capture(self, ctx) -> torch.cuda.CUDAGraph:
        """Capture one launch of ``ctx`` (after a warm-up launch that finishes lazy set-up)."""
        if not ctx.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        self.stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=self.stream, capture_error_mode="thread_local"):
            ctx.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        return graph

    def _output_dims(self) -> Tuple[int, int]:
        eng = self.engine.engine
        q = eng.get_tensor_shape(self.meta.boxes_name)[1]
        c = eng.get_tensor_shape(self.meta.logits_name)[2]
        return int(q), int(c)

    def wait(self) -> None:
        """Sleep until all work queued on this lane's stream has finished (no spinning)."""
        from anpr.inference.gpu_ops import StreamWaiter

        if self._waiter is None:
            self._waiter = StreamWaiter()
        self._waiter.wait(self.stream)

    def infer_async(self, batch: int) -> None:
        """Enqueue the engine on :attr:`stream` for the first ``batch`` rows of :attr:`input`.

        The caller fills ``self.input[:batch]`` on the same stream first. Outputs are copied to
        the pinned host mirrors asynchronously; call :meth:`fetch` to wait for them.
        """
        if not 1 <= batch <= self.meta.max_batch:
            raise ValueError(f"batch {batch} outside engine profile 1..{self.meta.max_batch}")
        with torch.cuda.stream(self.stream):
            if self.cuda_graphs:
                self.graphs[batch].replay()
            elif not self.contexts[batch].execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError("TensorRT execution failed")
            self.boxes_host[:batch].copy_(self.boxes[:batch], non_blocking=True)
            self.logits_host[:batch].copy_(self.logits[:batch], non_blocking=True)

    def fetch(self, image_sizes: Sequence[Tuple[int, int]], conf: float) -> List[List[Prediction]]:
        """Wait for this lane's stream and decode the last :meth:`infer_async` batch."""
        self.wait()
        n = len(image_sizes)
        return decode_outputs(
            self.boxes_host[:n].numpy(),
            self.logits_host[:n].numpy(),
            image_sizes,
            len(self.meta.class_names),
            conf,
            self.meta.num_select,
        )


class TrtDetector:
    """Image-level detector on a :class:`TrtLane` with GPU preprocessing.

    Same interface as :class:`anpr.detection.trained.RfdetrDetector` (``predict`` /
    ``predict_batch`` on BGR numpy images), so the evaluation and video scripts can score the
    direct-TensorRT path (GPU resize + normalisation + this module's decoding) against the
    reference ``RFDETRInference`` path.

    Args:
        engine_path: Exported engine.
        device: CUDA device.
    """

    def __init__(self, engine_path: Path, device: str = "cuda") -> None:
        from anpr.detection.trained import export_label

        self.engine = TrtEngine(engine_path)
        self.lane = self.engine.create_lane(device)
        self.device = torch.device(device)
        self.name = f"RF-DETR-S {export_label(Path(engine_path))} direct (GPU preprocessing)"

    def predict(self, image_bgr: np.ndarray, conf: float = 0.001) -> List[Prediction]:
        """Detect objects in a BGR image."""
        return self.predict_batch([image_bgr], conf)[0]

    def predict_batch(
        self, images_bgr: Sequence[np.ndarray], conf: float = 0.001
    ) -> List[List[Prediction]]:
        """Detect objects in up to ``max_batch`` BGR images per engine call."""
        from anpr.inference.gpu_ops import bgr_hwc_to_rgb_chw, resize_normalize

        meta = self.engine.meta
        results: List[List[Prediction]] = []
        for start in range(0, len(images_bgr), meta.max_batch):
            chunk = images_bgr[start : start + meta.max_batch]
            with torch.cuda.stream(self.lane.stream):
                for i, im in enumerate(chunk):
                    t = torch.from_numpy(np.ascontiguousarray(im)).to(
                        self.device, non_blocking=True
                    )
                    self.lane.input[i] = resize_normalize(
                        bgr_hwc_to_rgb_chw(t), meta.input_hw, meta.mean, meta.std
                    )[0]
            self.lane.infer_async(len(chunk))
            sizes = [(im.shape[1], im.shape[0]) for im in chunk]
            results += self.lane.fetch(sizes, conf)
        return results
