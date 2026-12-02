# ADR-0005: TensorRT FP16 in a multi-lane GPU pipeline with NVDEC, CUDA graphs and an NVENC encoder process

- **Status:** Accepted
- **Date:** 29 Nov 2026

## Context

Two-stage PyTorch inference took 293 ms per 4K frame. On this Windows laptop, TensorRT enqueues
blocked the CPU (WDDM driver), small kernels left the GPU idle between launches, the CPU slowed
to about 33% under GPU load (shared power budget), and CPU decoding and encoding collapsed.

## Decision

- Export RF-DETR-S to TensorRT FP16 with dynamic batch 1–8.
- Decode with NVDEC straight into GPU memory.
- Run two lanes, each with its own CUDA stream, contexts and buffers, and replay each stage as
  a captured CUDA graph.
- Cut all car crops in one kernel into one engine batch.
- Copy display frames into pinned shared memory, and draw and encode with NVENC in a separate
  process.
- Wait on blocking events, never by spinning.
- Keep the per-frame logic shared with the sequential reference.

## Alternatives considered

- TensorRT only, sequential: 7.4 FPS end to end.
- CPU encoding in the main process: the GIL contention and throttling cost 77–350 ms per frame.
- Spinning synchronisation: wastes the shared power budget.

## Consequences

- Detection pipeline: 19.6 FPS end to end, 98% GPU busy, identical detections (414 cars,
  278 plates matched on 100 frames).
- More moving parts (threads, a process, shared memory). Engines must be rebuilt per GPU and
  TensorRT version, and CUDA 12 drivers need `tensorrt-cu12`.
- Details: [07](../07-video-pipeline.md).
