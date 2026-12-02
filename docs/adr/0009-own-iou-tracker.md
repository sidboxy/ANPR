# ADR-0009: A small IoU + constant-velocity tracker instead of SORT/ByteTrack

- **Status:** Accepted
- **Date:** 29 Nov 2026

## Context

Readings must be grouped per car. Detection runs on every frame at 60 FPS, and cars move only a
few percent of their width between frames.

## Decision

Implement `IouTracker`:
- greedy IoU matching (≥ 0.3) against boxes predicted from a smoothed velocity (momentum 0.7);
- 30 frames of grace for missed detections.

Credit each plate to the smallest car box containing it.

## Alternatives considered

- SORT/ByteTrack/BoT-SORT (available through Ultralytics): Kalman filtering and two-pass
  association add complexity that this setting does not need. They remain the comparison if
  the benchmark shows fragmentation.
- DeepSORT: appearance embeddings cost GPU time.

## Consequences

- 1.13 tracks per readable vehicle and 0 identity switches on the test video.
- A car hidden for more than 0.5 s returns with a new id; `merge_by_plate` joins such tracks
  in the plates table.
