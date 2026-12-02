# ADR-0010: Evaluate the system per vehicle passage against blind, reusable ground truth

- **Status:** Accepted
- **Date:** 29 Nov 2026

## Context

The test split cannot show how the system behaves on real traffic, and frame-level metrics
over-weight cars that stay in view longer.

## Decision

- Unit: the vehicle passage.
- A reviewer types each tracked car's plate from full-resolution crops **before** seeing the
  model's reading, and marks cars as partial, unreadable or not a vehicle.
- Ground truth is stored per vehicle with its box in every frame, so later runs are mapped to it
  by box overlap.
- Metrics: accuracy, capture, precision, CER, reading-method comparison, accuracy by plate
  width, tracking quality.

## Alternatives considered

- Frame-level plate accuracy: biased towards slow cars.
- Labelling the model's output as correct or wrong: anchors the reviewer on the model.

## Consequences

- 80.7% accuracy (25/31), precision 61% (75.8% with valid-format reporting), and every error
  explained.
- One video and 31 readable cars (95% interval about 64–91%). Detection recall on video is not
  measured.
- Details: [09 §3](../09-evaluation.md#3-end-to-end-unseen-video).
