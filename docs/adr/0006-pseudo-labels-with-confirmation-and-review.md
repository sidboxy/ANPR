# ADR-0006: Create CarLongPlate text with PaddleOCR proposals, multi-view confirmation and human review

- **Status:** Accepted
- **Date:** 29 Nov 2026

## Context

CarLongPlate (4,904 Vietnamese plate crops) has boxes but no text. Typing everything was not
feasible. Trusting an OCR engine would teach its errors and would make a test set that measures
agreement with that engine.

## Decision

- PaddleOCR proposes a reading.
- A proposal is auto-accepted only if it fits the Vietnamese format (after position-wise
  correction) and is confirmed: the same string read confidently and uncorrected on at least
  2 other views, or a second engine agrees.
- Everything else goes to a keyboard-driven review page.
- Only human-reviewed labels may enter test.
- Near-duplicate strings are audited, and fixes are recorded in `label_corrections.csv`.

## Alternatives considered

- EasyOCR + PaddleOCR agreement: EasyOCR misreads the Vietnamese font (0/40 agreement).
- Pseudo-labels in test: rejected as circular.

## Consequences

- 3,184 proposals auto-accepted and 1,720 reviewed. Final: 3,558 reviewed CarLongPlate
  labels, 1,093 skipped, 251 unreadable.
- PaddleOCR keeps a head start on CarLongPlate test, which is marked in every results table.
- Details: [04 §8](../04-data.md#8-ocr-ground-truth-for-carlongplate).
