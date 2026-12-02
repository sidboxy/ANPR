# ADR-0008: Read every plate in every frame and decide once per car by weighted vote

- **Status:** Accepted
- **Date:** 29 Nov 2026

## Context

The first plan was to read a car's plate only when a better crop appeared, to save GPU time.
A single frame is often blurred, partial or occluded.

## Decision

Read every detected plate in every frame (a third CUDA graph per lane, about 1 ms of GPU time).
Credit each reading to its car via the tracker, and vote per track with weight
`confidence × format factor` (0.25 for off-format strings) after region-specific post-processing.
Report a plate once it has 2 or more agreeing readings.

## Alternatives considered

- Best-crop selection: one bad frame decides the result.
- Most confident single reading: 74.2% vs 80.7% for the vote on the test video.

## Consequences

- Accuracy 80.7%, against 61.3% for a random frame and 74.2% for the best frame.
- 6,698 readings for 3,600 frames. The voting work in the encoder process contributes to the
  host-side limit (12 FPS).
- Details: [08](../08-tracking-and-voting.md), [07 §8](../07-video-pipeline.md#8-ocr-inside-the-pipeline).
