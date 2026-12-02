# 08 · Tracking, voting and plate-format rules

These components turn per-frame plate readings into **one plate per vehicle**. They run in
the encoder process, the one place that sees frames in order
(`anpr.inference.encoder_process` → `anpr.tracking.plate_tracker.PlateTracker`).

```mermaid
flowchart LR
  F[frame: car boxes,<br/>plate boxes, readings] --> T[IouTracker<br/>car → track id]
  T --> O[plate_owners<br/>reading → car]
  O --> V[PlateVoter per track<br/>post-process + weighted vote]
  V --> R[tracks.csv: one row per track]
  R --> M[merge_by_plate<br/>plates.csv: one row per plate]
```

## 1. Tracker

`anpr.tracking.iou_tracker.IouTracker` ([ADR-0009](adr/0009-own-iou-tracker.md))

- Each track predicts its next box from a **smoothed velocity** (constant-velocity model,
  momentum 0.7).
- Detections are matched to the predicted boxes **greedily by IoU** (≥ 0.3), each used once.
- A track survives **30 missed frames** (0.5 s at 60 FPS) in the pipeline; the class default
  is 15.
- **Why not SORT, ByteTrack or DeepSORT:** detection runs on every frame at 60 FPS, so a car
  moves only a few percent of its width between frames and overlap links detections
  reliably in lane traffic. The tracker's only job is to group one car's readings, so a Kalman
  filter or appearance features would add cost for little gain. The benchmark measured the
  choice: 4 of 31 readable cars split into two tracks, **0 identity switches**.

## 2. Which car a plate belongs to

`plate_owners`: a reading is credited to the **smallest** car box containing at least half of
the plate. In queueing traffic the nearer car's box also covers the plate of the car behind
it, while the farther car's box never reaches the nearer car's plate.

## 3. Weighted vote

`anpr.recognition.voting.PlateVoter`

1. Post-process each reading with the region's rules (`extract_plate`, §4).
2. Ignore readings shorter than 4 characters (partial plates).
3. Weight = confidence × (1 if the string fits the format, else 0.25). Off-format strings can
   still win when nothing valid exists, for example a foreign plate.
4. The winner is the string with the highest total weight (ties: more readings).
5. Report the plate once it has at least **2** agreeing readings (`min_support`); the label
   shows `PLATE?` while support is low.
6. Keep the single most confident reading too, so "best frame" and "vote" can be compared.

Example from the test video: the most confident single reading of `MW51VSU` was `MA51VSU`,
but the vote over its 171 readings gave the right string.

## 4. Plate-format rules

`anpr.data.plate_text`

| Region | Valid formats | Position-wise correction | Used for |
|---|---|---|---|
| IN | `SS NN L{0-3} NNNN` with real state codes; BH series `NN BH NNNN L[L]` | none (validation only) | NP_1 analysis, OCR evaluation |
| VN | `NN L[L] [N]NNNN[N]` | letter slot 0→D 2→Z 4→A 5→S 6→G 8→B; digit slots the reverse | Pseudo-labels, OCR evaluation |
| GB | current `LL NN LLL`; older prefix `L NNN LLL` and suffix `LLL NNN L` | 7-character current format only: letter slots 0→O 2→Z 4→A 5→S 6→G 7→T 8→B | The UK test video |

`extract_plate(text, region)` tries, in order:

1. the reading, if valid;
2. its corrected form, if valid;
3. the reading without overlay words (`TEMP`, the `IND` hologram);
4. for a reading longer than any legal plate, the longest valid plate inside it, so
   `MH01AL9693AUTOHANGAR` → `MH01AL9693`;
5. otherwise the corrected reading, unchanged. Short off-format readings are not cut, because
   fancy registrations exist.

**Why GB rules were added:** the recogniser learned from Indian and Vietnamese plates, which
put digits where UK plates have letters, and UK plates draw O and 0 with the same glyph.
Early readings `GX150GJ` and `KH0522K` become `GX15OGJ` and `KH05ZZK`. Without the rules,
video accuracy falls from 80.7% to 51.6%. These rules encode public UK format knowledge, but
they were written after inspecting early readings of the test video. That is a form of tuning
on test data, and it is disclosed in [09](09-evaluation.md#3-end-to-end-unseen-video).

## 5. Outputs

| File | One row per | Key columns |
|---|---|---|
| `<run>_tracks.csv` | Car track with readings | track_id, plate (voted), valid_format, support, reads, share, best_read, best_conf, best_frame, first_frame, last_frame, car_frames |
| `<run>_plates.csv` | Distinct plate (support ≥ 2) | plate, valid_format, support, reads, best_conf, best_frame, first/last frame, track_ids |

Final run: 74 car tracks, 49 with readings, 6,698 readings, **41 distinct plates**, 33 of them
in valid UK format.

## 6. Code map

| File | Responsibility | Tests |
|---|---|---|
| [`anpr.tracking.iou_tracker`](api/anpr.tracking.md#anprtrackingiou_tracker) | Tracker, IoU matrix, greedy matching | `test_tracking` |
| [`anpr.tracking.plate_tracker`](api/anpr.tracking.md#anprtrackingplate_tracker) | Ownership, per-track vote, rows, merge by plate, CSV | `test_tracking` |
| [`anpr.recognition.voting`](api/anpr.recognition.md#anprrecognitionvoting) | Weighted vote | `test_tracking` |
| [`anpr.data.plate_text`](api/anpr.data.md#anprdataplate_text) | IN/VN/GB validation, correction, extraction | `test_plate_text`, `test_ocr_eval` |

`tests/test_tracking.py` has 16 tests covering all three modules.
