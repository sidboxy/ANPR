# ADR-0002: Split every dataset by plate text, not by image

- **Status:** Accepted
- **Date:** 27 Nov 2026

## Context

NP_1's video frames repeat the same car up to 41 times, and CarLongPlate photographs the same
cars up to 109 times. A random image-level split would put near-identical images of one car in
train and test, inflating every metric.

## Decision

Group images by `plate:<text>` (the image id if the text is invalid) and assign whole groups:
70/15/15, stratified by source folder, seed 42, largest groups first, each to the split
furthest below its target. NP_1's OCR crops reuse the detector's split. CarLongPlate is split
by **unique plate** so that train gets enough distinct plates. Label corrections are applied
before splitting.

## Alternatives considered

- Image-level random split: leaks (rejected).
- Balancing crop counts for CarLongPlate: left train with only 71 distinct plates (replaced).

## Consequences

- 0 plate numbers in more than one split (checked automatically).
- Small test sets for CarLongPlate (22 plates), so plate-averaged accuracy is also reported.
- The same split flows into every derived dataset, so review and cleaning never move images.
