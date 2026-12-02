# 11 · Limitations and roadmap

What a reader should know before relying on the results, and the planned next steps in order
of expected value.

## Limitations

| Area | Limitation | Evidence |
|---|---|---|
| Detection data | All 1,521 training images are close-ups of one car; no wide traffic scenes | [04 §5](04-data.md#5-data-analysis): 100% of cars COCO-large |
| Detection data | Vehicle boxes are machine labels; accepted images were not all checked | [04 §2](04-data.md#2-vehicle-auto-labelling) |
| Detection data | One plate labelled per image | NP_1 format |
| Detection model | Stage 1 misses distant cars and vans | [05 §5](05-detection-models.md#5-the-fix-two-stage-inference-with-one-model): 3.9 vs 20.9 cars/frame for COCO |
| Detection model | Whole-frame failure explained, not yet proven by an ablation | [05 §4](05-detection-models.md#4-testing-on-real-traffic-whole-frame-detection-fails-on-plates) |
| Recognition | D/O and W/M confusions from the Indian/Vietnamese character mix | [09 §3](09-evaluation.md#every-error): 5 of 6 video errors |
| Recognition | Two-row plates read out of order (68.9% on tall crops) | [09 §2](09-evaluation.md#2-ocr) |
| Recognition | Plates under about 120 px wide almost never read right | [09 §3](09-evaluation.md#results) |
| Pipeline | 12 FPS with OCR at 74% GPU use: host-side limit | [07 §8](07-video-pipeline.md#8-ocr-inside-the-pipeline) |
| Evaluation | One video, 31 readable vehicles (95% interval about 64–91%) | [09 §3](09-evaluation.md#what-this-result-claims-and-what-it-does-not) |
| Evaluation | GB rules written after seeing this video | [08 §4](08-tracking-and-voting.md#4-plate-format-rules) |
| Evaluation | Video detection recall not measured | [09 §3](09-evaluation.md#what-this-result-claims-and-what-it-does-not) |
| Scope | Cars only; no region of interest, no results UI | [01](01-overview.md) |
| Licences | NP_1, CarLongPlate and SVTRv2 weights unverified | [10 §6](10-code-quality-and-testing.md#6-licences) |

## Roadmap

| Priority | Item | Expected effect | Effort |
|---|---|---|---|
| 1 | Report only valid-format plates (default) | Precision 61% → 76%, accuracy unchanged | minutes |
| 2 | Ignore plates < 120 px when voting | Fewer wrong votes; precision up | minutes |
| 3 | Constrained CTC decoding per format slot | D vs O decided by the image; fixes up to 4 of 6 video errors with no retraining | hours |
| 4 | Credit plates to the crop they were detected in | Removes wrong-car attributions | hours |
| 5 | Host-side profile of lanes and encoder; move tracking and voting out of the drawing path | Throughput back towards 19.6 FPS | a day |
| 6 | Re-detect plates every N frames on tracked cars; INT8 engine after an accuracy check | Less GPU time in stage 2 (about 70% of the GPU budget) | days |
| 7 | Scale-sweep ablation on the test split | Confirms the whole-frame failure cause | hours |
| 8 | Multi-car street images + expanded scale augmentation; retrain RF-DETR | Stage 1 finds distant cars and vans | days |
| 9 | Synthetic UK-font plates (and a public UK set) for OCR | Fixes the O/W rarity at the source | days |
| 10 | Second UK video, night/rain footage, detection GT on sampled frames | Clean generalisation figure and detection recall | days |
| 11 | Region of interest, results UI, more vehicle classes (two-wheelers with two-row plates, trucks, autos via Grounding DINO labelling) | Product scope | weeks |
| 12 | Licence verification, or retraining from licence-clean data | Commercial use | - |
