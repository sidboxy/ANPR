# 07 · Video pipeline

Bosch brief: **4c. performance metrics** (throughput) and the deployment design.
Entry point: `scripts/run_pipeline.py` → `anpr.inference.gpu_pipeline.GpuVideoPipeline`.
Decision record: [ADR-0005](adr/0005-tensorrt-gpu-pipeline.md).

## 1. Goal and starting point

Two-stage detection on 4K video in plain PyTorch took **293 ms per frame**, 3.4 FPS for the
model alone, before decoding and encoding. The target was the highest end-to-end throughput
on one laptop GPU with **identical detections**.

## 2. Results

| Run | Frames | End-to-end FPS | GPU busy | Frames with a plate |
|---|---:|---:|---:|---:|
| PyTorch FP32, sequential (two-stage) | 1,800 | not measured (model alone ≈ 3.4) | - | 94.8% |
| TensorRT FP16, sequential | 3,600 | **7.4** | - | 94.7% |
| GPU pipeline, detection only | 3,600 | **19.6** | 98.4% | 95.1% |
| GPU pipeline + OCR (final) | 3,600 | **12.0** | 74.3% | 94.8% |

Source: `results/Traffic-Flow-In-SnapYT.App/summary.json`. On 100 frames, the pipeline's
detections were matched box by box against the plain path: all 414 cars and 278 plates
matched one to one.

## 3. Optimisation ledger

Measurements marked *(dev)* come from short development benchmarks and are not stored as
report files.

| # | Change | Problem it solved | Effect |
|---|---|---|---|
| 0 | Two-stage RF-DETR-S, PyTorch FP32 | - | 293 ms model time / frame |
| 1 | **TensorRT FP16 engine**, dynamic batch 1–8 | PyTorch overhead, FP32 maths | Test latency 79 → 18 ms; video 293 → 136 ms / frame; accuracy unchanged |
| 2 | **Resize to 512 before RF-DETR's preprocessing** | The library resized 4K frames and large crops on the CPU | 136 → 70 ms / frame; AP moved ≤ 0.002. **7.4 FPS end to end**, about 40 ms of it CPU 4K decoding |
| 3 | **NVDEC decoding** into GPU memory, NV12 → RGB in one kernel | CPU decoding of 4K AV1 took about 40 ms / frame. PyNvVideoCodec's simple decoder fails on this AV1 file, so its low-level demuxer and decoder are used | About 3 ms / frame *(dev)*; frames never visit the CPU before inference |
| 4 | **Direct TensorRT runner + GPU preprocessing** (`trt_runner`, `gpu_ops`) | The reference runner takes one CPU image and synchronises after each call | Work is enqueued on any stream without syncing; AP parity within 0.001 |
| 5 | **CUDA graphs** per stage and batch size | Under Windows' WDDM driver a TensorRT enqueue blocked the CPU for the whole inference; 1.2 ms of small kernels took 6–16 ms of wall time *(dev)* | One image 15.1 → 9.8 ms of GPU time *(dev)*; launching no longer blocks |
| 6 | **Two lanes** (each its own stream, contexts and buffers) | Stage 2 needs the stage-1 boxes on the host: a forced sync per frame | While one lane waits, the other's kernels run |
| 7 | **One batch for all car crops**, cut by one kernel (`bilinear_crops`) | One engine call and one resize per car | 2–5 crops (3.5 on average) in one call |
| 8 | **Encoder in its own process + NVENC + pinned shared memory** | CPU throttled to about 33% under GPU load (shared power budget); CPU encoding went from 8–15 ms to 77–350 ms / frame *(dev)*; drawing took the GIL from the GPU threads | NVENC needs about 2 ms of host time per 1080p frame and no CUDA cores |
| 9 | **Blocking CUDA events**, no spin-waiting | Spinning burns CPU power the GPU needs | Threads sleep until the GPU signals |
| = | Detection pipeline | | **19.6 FPS**, 98% GPU, 51 ms wall time / frame (2.7× the sequential TensorRT run) |

## 4. Design

```mermaid
sequenceDiagram
  participant D as Decode thread
  participant L as Lane thread (×2)
  participant G as GPU (lane stream)
  participant E as Encoder process
  D->>G: NVDEC decode, NV12→RGB into ring slot, record event
  L->>G: wait for event, replay graph stage 1 (resize, normalise, engine)
  L->>G: replay display graph (1080p downscale → pinned shared memory)
  G-->>L: car boxes (pinned host buffer)
  L->>L: select crops (cars ≥ 300 px, pad 10 %)
  L->>G: replay graph stage 2 [batch N] (crop all cars, engine)
  G-->>L: plate boxes
  L->>G: replay OCR graph [batch ≤ 16] (crop all plates, SVTRv2-T)
  G-->>L: logits → CTC decode
  L->>E: frame index, boxes, readings, shared-memory slot
  E->>E: reorder, track, vote, draw, NVENC → MP4, JSONL, CSV
```

- **Frames stay on the GPU** from decode to model input. OpenCV decoding into pinned buffers
  is the fallback (`--decoder opencv`).
- **Bounded queues** between all workers cap GPU memory use.
- **CUDA graphs:** each stage body (copy, resize, normalise, engine, copy to pinned memory)
  runs once eagerly as warm-up, then is captured. Each lane holds one stage-1 graph per ring
  slot, and one stage-2 graph and one OCR graph per batch size.
- **Pinned memory** for every device↔host copy, so copies are asynchronous.
- **Shared logic:** `select_crops`, `collect_plates` and `plates_for_vehicle` are used by
  both this pipeline and the sequential reference, so the results agree.

```python
# src/anpr/inference/gpu_pipeline.py · FusedLane._capture
with torch.cuda.stream(stream):
    body()            # warm-up: lazy TensorRT / kernel initialisation is not capturable
stream.synchronize()
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph, pool=self._pool, stream=stream, capture_error_mode="thread_local"):
    body()
```

## 5. Configuration

`PipelineConfig` (all options are exposed by `run_pipeline.py`, see the
[CLI reference](api/cli.md#run_pipeline)):

| Field | Default | Meaning |
|---|---|---|
| `lanes` | 2 | Concurrent CUDA-stream lanes |
| `decoder` / `encoder` | `nvdec` / `nvenc` | Hardware decode and encode; `opencv` / `cpu` fallbacks |
| `cuda_graphs` | True | Replay captured graphs instead of plain enqueues |
| `vehicle_conf`, `plate_conf` | 0.4, 0.4 | Stage-1 and stage-2 thresholds |
| `min_vehicle_width` | 300 | Cars narrower than this (source px) are not searched |
| `pad` | 0.1 | Car-crop padding per side |
| `ocr_pad` | 0.05 | Plate-crop padding (same as OCR evaluation) |
| `plate_region` | `GB` | Format rules for post-processing and voting |
| `track_iou`, `track_max_missed` | 0.3, 30 | Tracker settings |
| `out_width` | 1920 | Output video width |

## 6. Where the time goes

- **Detection is compute-bound:** 98% GPU busy at 51 ms / frame. About 70% of GPU time is
  stage 2, the plate pass on every car crop of every frame. The next gains come from doing
  less GPU work, not from more pipelining (see [11](11-limitations-and-roadmap.md)).
- **Thermal variation:** identical detection-only runs ranged from 12.6 to 16.4 FPS on one day
  (about ±15%) *(dev)*. Short runs understate throughput, because start-up dominates them, so
  comparisons use the full video and repeats.

## 7. Portability

TensorRT engines are tied to the GPU model and TensorRT version that built them: re-run the
export scripts on any new machine. CUDA 12 drivers need `tensorrt-cu12`.

## 8. OCR inside the pipeline

**Read every plate in every frame, decide per car**
([ADR-0008](adr/0008-read-every-plate-vote-per-car.md)):

- With TensorRT, reading all plates of a frame costs about 1 ms of GPU time, against about
  55 ms of detection.
- Voting over all readings beats the single most confident reading (80.7% vs 74.2%,
  [09](09-evaluation.md#3-end-to-end-unseen-video)).
- So the first plan, reading only when a better crop appears, was dropped.

**Third CUDA graph per lane.**

1. Plate boxes are grown by 5% and cut from the fp16 frame on the GPU.
2. They are resized to 32 × 128 into the recogniser's input buffer.
3. The SVTRv2-T engine runs on up to 16 crops at once.
4. Logits are copied to pinned host memory and CTC-decoded on the host.

The last batch is left running and collected after the lane's next wait, which saves one host
round trip per frame.

```python
# src/anpr/inference/gpu_pipeline.py
def _ocr_body(self, batch):                          # captured once per batch size 1..16
    self.ocr_rois_dev[:batch].copy_(self.ocr_rois_host[:batch], non_blocking=True)
    fill_ocr_input(self.frame_half, self.ocr_rois_dev[:batch], self.ocr.input)
    self.ocr.enqueue(batch)

def fill_ocr_input(frame_half, rois, out):
    dst = bilinear_crops(frame_half[0], rois[:, 1:], tuple(out.shape[-2:]), out)
    dst.round_().div_(127.5).sub_(1.0)               # uint8 rounding, then [-1, 1] as in training
```

**Bug found during integration: crop coordinates in fp16.**

- The first version cut crops with torchvision's `roi_align`. On an fp16 frame it computes
  its *sampling coordinates* in fp16 too.
- Above x = 2048, fp16 can represent only every second pixel, so crops on the right half of a
  4K frame were shifted by up to 2 px.
- It was replaced by `gpu_ops.bilinear_crops`, which uses fp32 coordinates and reproduces
  `cv2.resize`. This fixed the plate crops and the stage-2 car crops alike.
- A unit test checks that GPU and OpenCV crops agree within one grey level.

**Cost.**

| Measure | Detection only | With OCR |
|---|---:|---:|
| End-to-end FPS | 19.6 | 12.0 |
| GPU busy | 98.4% | 74.3% |
| Wall time per frame | 51.0 ms | 83.5 ms |
| Encoder process per frame | 5.7 ms | 20.0 ms |
| OCR engine per crop | - | 0.83 ms (batch 16) |
| Plate readings / distinct plates | - | 6,698 / 41 |

The recogniser itself adds about 2–3 ms of GPU time per frame. Yet throughput fell, while GPU
use also fell to 74%, so the GPU now waits part of the time. The new limit is on the host
side: the encoder process does about 3.5× more work per frame (tracking, voting, labels), and
the lanes do more host work. The two runs were also on different days (±15% thermal
variation). The next step is a host-side profile ([11](11-limitations-and-roadmap.md)).

## 9. Code map

| File | Responsibility | Tests |
|---|---|---|
| [`anpr.inference.trt_runner`](api/anpr.inference.md#anprinferencetrt_runner) | Engine, lanes, per-batch contexts and graphs, output decoding | `test_gpu_pipeline` |
| [`anpr.inference.gpu_ops`](api/anpr.inference.md#anprinferencegpu_ops) | NV12→RGB, resize/normalise, exact bilinear crops, display downscale, blocking waits | `test_gpu_ops` (6, on CPU tensors) |
| [`anpr.inference.gpu_pipeline`](api/anpr.inference.md#anprinferencegpu_pipeline) | Decode thread, lanes, fused graphs, OCR graph, queues, shared memory, statistics | `test_gpu_pipeline` (5) |
| [`anpr.inference.encoder_process`](api/anpr.inference.md#anprinferenceencoder_process) | Reorder, track, vote, draw, NVENC, CSV (no torch import at module level) | pipeline runs |
| [`anpr.recognition.trt_ocr`](api/anpr.recognition.md#anprrecognitiontrt_ocr) | OCR engine lane, pinned logits, CTC decode | export parity |
| [`scripts/run_pipeline.py`](api/cli.md#run_pipeline) | CLI | - |
