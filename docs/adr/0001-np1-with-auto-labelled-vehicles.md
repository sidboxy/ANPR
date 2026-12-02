# ADR-0001: Use NP_1 and create vehicle boxes automatically

- **Status:** Accepted
- **Date:** 27 Nov 2026

## Context

No open dataset was found with Indian vehicles carrying **both** vehicle boxes and plate
text under a clear licence. Candidates had plate boxes without text (Traffic vehicles OD),
conflicting licences (DataCluster), a single vehicle type (witvix trucks), other countries'
plates (CCPD, UFPR-ALPR, AOLP, UC3M-LP), or no public images or plate labels (Indian-LPR, IDD).
NP_1 has 1,696 Indian images in Pascal VOC, each with a plate box whose object name is the
human-typed plate text, but no vehicle boxes.

## Decision

Use NP_1. Add vehicle boxes automatically with two COCO-pretrained detectors (YOLO11x primary,
RT-DETR-x second opinion), fused by class-agnostic Weighted Boxes Fusion. Assign the plate to
the vehicle that contains it, tier every image as accept/review/reject, and review flagged
images by hand, one decision per vehicle.

## Alternatives considered

- Labelling a whole dataset by hand: too slow for the deadline.
- A dataset with vehicle boxes but no plate text: OCR ground truth would have to come from an
  OCR engine, which puts its errors into the test labels.
- Grounding DINO as labeller: the only option for auto-rickshaws, but unnecessary for cars;
  kept for later classes.

## Consequences

- Plate text (the hard part) is human; vehicle boxes (the easy part) are machine-made and
  checked where uncertain: 1,275 accepted automatically, 198 vehicle decisions in review.
- Accepted vehicle boxes are not all human-checked. A 100-image audit sample is saved.
- The NP_1 source URL and licence still need confirmation.
- Details: [04 · Data](../04-data.md#part-a-detection-dataset).
