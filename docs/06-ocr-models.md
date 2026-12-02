# 06 · OCR models

Bosch brief: **2. models**, **3. train and test**, **4b. model architecture**. Data in
[04 · Part B](04-data.md#part-b-ocr-dataset), metrics in [09](09-evaluation.md#2-ocr).

## 1. Candidates

| Model | Type | Training | Why included |
|---|---|---|---|
| EasyOCR | CRAFT text detector + CRNN recogniser | zero-shot | Popular general OCR baseline |
| PaddleOCR *rec* | PP-OCRv4 English recogniser (CTC) on the crop | zero-shot | Strong general recogniser; also the pseudo-labeller |
| PaddleOCR *det+rec* | Text-line detection first, then recognition per line | zero-shot | Splits two-row plates into lines |
| CRNN (ours) | VGG-style CNN → 2-layer BiLSTM → CTC, 6.38 M params | from scratch | Fully explainable; tests whether our data alone is enough |
| **SVTRv2-T** (ICCV 2025) | 3-stage mixing encoder → RCTC head (CTC), 5.11 M params | zero-shot and fine-tuned | State-of-the-art CTC recogniser; a single pass with a fixed shape exports cleanly to TensorRT |
| PARSeq-tiny | ViT encoder + autoregressive decoder | not run | Planned if time allowed; its decoder loop is harder to batch in TensorRT |

## 2. Architectures

```text
CRNN      crop 32x128 -> CNN (height 32 -> 1, width 128 -> 32 columns) -> BiLSTM x2
          -> linear: 37 classes per column (blank + 0-9 + A-Z) -> greedy CTC decode
SVTRv2-T  crop 32x128 -> conv mixing (local strokes) -> global self-attention (whole plate)
          -> 256x4x32 feature map -> RCTC head: learned attention over the 4 rows per column
          -> 37 classes per column -> greedy CTC decode
```

- **CTC** needs only the plate string, not character positions. Decoding takes the best class
  per column, merges repeats and drops blanks (`anpr.recognition.codec`).
- **CRNN's known limit:** fixed pooling folds both rows of a two-row plate onto the same
  columns. SVTRv2's RCTC head lets each column choose which row to read.
- **SVTRv2 integration** (`anpr.recognition.models`):
  - OpenOCR's model code is vendored unmodified in `src/anpr/recognition/third_party/openocr`
    (Apache-2.0, excluded from linting).
  - The English weights (Union14M-L-Filter, 3.2 M real text images) are loaded with
    `weights_only=True`, so a downloaded file cannot run code.
  - The classifier rows for blank, 0–9 and A–Z are **selected** from the 95-class head rather
    than re-initialised, so fine-tuning starts from a working plate reader. A test checks that
    the wrapper equals OpenOCR's head exactly.

## 3. Training recipe

`scripts/train_ocr.py`

| Setting | Value | Why |
|---|---|---|
| Input | 32 × 128, stretched, RGB in [-1, 1] | OpenOCR's input; plates have a near-fixed aspect ratio |
| Loss | CTC | Strings only |
| Optimiser | AdamW, one-cycle LR, AMP FP16, gradient clipping 5. SVTRv2: lr 2e-4, wd 0.05. CRNN: lr 1e-3, wd 1e-4 | OpenOCR's recipe with a fine-tuning LR: its from-scratch LR of 5e-4 overwrote the pretrained features and lost accuracy on unseen plates |
| Batch / epochs | 128; SVTRv2 30, CRNN 60 | 20–30 s per SVTRv2 epoch on the RTX 2050 |
| Sampling | Source-balanced (`source_balanced_weights`): each source has equal total weight | 2,661 CarLongPlate crops cover only 104 plates; without balancing they would dominate the 1,170 NP_1 crops |
| Augmentation (`AugmentConfig`) | Box jitter 0–15% per side, ±3% shift; rotation ±6°, shear 0.15; blur, downscale 0.4–0.9×, JPEG, grey, noise, brightness/contrast ±35% | Imitates stage-2 boxes and small, blurred video plates |
| Checkpoint selection | Best plate-averaged val exact match, averaged over sources | A car seen 90 times counts as much as one seen once; each country counts the same |

## 4. Training results (validation)

| Run | Best epoch | Val macro (plate-averaged) | Val NP_1 | Val CarLong |
|---|---:|---:|---:|---:|
| SVTRv2-T fine-tuned, NP_1 + CarLong (`runs/ocr/svtrv2_t`) | 25 | **88.7%** | 78.7% | 98.7% |
| SVTRv2-T fine-tuned, NP_1 only (`runs/ocr/svtrv2_t_np1_only`) | 21 | 78.9% (NP_1 only) | 78.9% | - |
| CRNN from scratch, NP_1 + CarLong (`runs/ocr/crnn`) | 58 | 49.4% | 23.9% | 74.9% |

- SVTRv2 reaches 80% macro after the first epoch and converges in about 5 epochs.
- **CRNN** reads nothing for its first epochs. With about 720 distinct training strings it
  memorises the repeated CarLongPlate cars instead of learning characters, which is direct
  evidence for pretrained initialisation.

## 5. Selection

On the test split ([09](09-evaluation.md#2-ocr)), the fine-tuned SVTRv2-T (NP_1 + CarLong) has the
best exact-match accuracy on every slice except tall plates: 91.8% overall, 79.5% NP_1, 99.3%
CarLongPlate. It was selected and exported to TensorRT FP16
([ADR-0007](adr/0007-svtrv2-t-recogniser.md)).

## 6. Export

`scripts/export_ocr_trt.py`: checkpoint → ONNX (opset 17) → TensorRT FP16, dynamic batch 1–16.
Before the engine is written, the ONNX graph is checked against PyTorch with onnxruntime, and
the engine's logits against PyTorch on random inputs. On the test split the engine scores
identically to PyTorch (91.8%), at 2.2 ms/crop at batch 1 and 0.83 ms/crop at batch 16,
against 8.3 ms in PyTorch.

## 7. Code map

| File | Responsibility | Tests |
|---|---|---|
| [`anpr.recognition.codec`](api/anpr.recognition.md#anprrecognitioncodec) | Character set, CTC encode/decode | `test_ocr_models` |
| [`anpr.recognition.models`](api/anpr.recognition.md#anprrecognitionmodels) | CRNN, SVTRv2 wrapper, pretrained loading, checkpoint recogniser | `test_ocr_models` (11) |
| [`anpr.recognition.data`](api/anpr.recognition.md#anprrecognitiondata) | Dataset, augmentation, balanced sampling | `test_ocr_data` |
| [`anpr.recognition.engines`](api/anpr.recognition.md#anprrecognitionengines) | PaddleOCR, EasyOCR adapters | `test_ocr_eval` |
| [`anpr.recognition.trt_ocr`](api/anpr.recognition.md#anprrecognitiontrt_ocr) | TensorRT recogniser | export parity checks |
| [`scripts/train_ocr.py`](api/cli.md#train_ocr) | Training loop | - |

## 8. Reproduce

```bash
# (py3.12) training
python scripts/train_ocr.py --model svtrv2 --name svtrv2_t --epochs 30
python scripts/train_ocr.py --model svtrv2 --name svtrv2_t_np1_only --sources np1 --epochs 30
python scripts/train_ocr.py --model crnn --name crnn --epochs 60
# (py3.9) zero-shot engines
python scripts/evaluate_ocr.py --engine paddle
python scripts/evaluate_ocr.py --engine paddle-det
python scripts/evaluate_ocr.py --engine easyocr
# (py3.12) trained models, pretrained SVTRv2, TensorRT
python scripts/evaluate_ocr.py --engine svtrv2-pretrained
python scripts/evaluate_ocr.py --engine checkpoint --checkpoint runs/ocr/svtrv2_t/best.pt
python scripts/export_ocr_trt.py --checkpoint runs/ocr/svtrv2_t/best.pt
python scripts/evaluate_ocr.py --engine trt --trt-engine weights/export/ocr_svtrv2_t_fp16/svtrv2_t_fp16.trt
```
