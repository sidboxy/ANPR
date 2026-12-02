# Video ANPR benchmark

Run: `results\Traffic-Flow-In-SnapYT.App\Traffic-Flow-In-SnapYT.App_pipeline_nvdec_2lane_graphs_ocr.jsonl`. Ground truth: `data\review\video_gt\Traffic-Flow-In-SnapYT.App` (61 vehicles).

Accuracy = readable vehicles whose plate was reported exactly right; precision = correct reports / all reports; capture = readable vehicles with at least one plate reading.

| variant | readable vehicles | accuracy | capture | precision | reports | mean CER | single frame | most confident frame | vote |
|---|---|---|---|---|---|---|---|---|---|
| vote + GB format rules | 31 | 80.7 | 100.0 | 61.0 | 41 | 5.5 | 61.3 | 74.2 | 80.7 |
| vote, no format rules | 31 | 51.6 | 100.0 | 38.1 | 42 | 12.4 | 38.7 | 51.6 | 51.6 |
| vote + GB rules, valid-format reports only | 31 | 80.7 | 100.0 | 75.8 | 33 | 5.5 | 61.3 | 74.2 | 80.7 |

## Single-frame accuracy by plate width (vote + GB format rules)

| plate width | reads | exact |
|---|---|---|
| 0-80px | 66 | 0.0 |
| 80-120px | 344 | 8.4 |
| 120-160px | 1523 | 56.3 |
| 160-200px | 3169 | 77.1 |
| 200-maxpx | 1134 | 73.8 |

## Tracking

- tracks mapped to GT vehicles: 65
- tracks per readable vehicle: 1.129 (4 vehicles split into several tracks)
- identity switches (a track covering two vehicles): 0

## Report outcomes (vote + GB format rules)

- correct: 25
- on_partial_vehicle: 5
- on_unreadable_vehicle: 5
- wrong_text: 6
