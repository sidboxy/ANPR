# ADR-0007: Fine-tuned SVTRv2-T as the plate recogniser

- **Status:** Accepted
- **Date:** 29 Nov 2026

## Context

The recogniser must read Indian (and later other) plates accurately and run inside a GPU
pipeline that is already busy, ideally as one batched TensorRT call per frame.

## Decision

Fine-tune SVTRv2-T (OpenOCR, ICCV 2025; 5.11 M params, CTC) from its English weights on NP_1 +
CarLongPlate with source-balanced sampling, lr 2e-4, and selection on plate-averaged val
accuracy. Vendor the model code unmodified. Export to TensorRT FP16 with dynamic batch 1–16.

## Alternatives considered

- EasyOCR (7.1% exact), PaddleOCR rec/det+rec (69.3% / 76.2%, CPU, 74–114 ms/crop).
- CRNN from scratch (61.1%): too few distinct strings to learn characters.
- PARSeq-tiny: not run; its autoregressive decoder is harder to batch in TensorRT.

## Consequences

- 91.8% exact overall (NP_1 79.5%, CarLongPlate 99.3%) and CER 1.5%, with identical
  accuracy in TensorRT at 0.83 ms/crop at batch 16.
- Two-row plates remain weaker (68.9%; PaddleOCR det+rec 73.3%).
- The pretrained weights' training-data licence is unverified.
- Details: [06](../06-ocr-models.md), [09 §2](../09-evaluation.md#2-ocr).
