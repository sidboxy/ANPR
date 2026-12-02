# Glossary

| Term | Meaning in this project |
|---|---|
| ADR | Architecture Decision Record: one page per significant design decision ([adr/](adr/README.md)) |
| ANPR | Automatic number-plate recognition: find plates in images and read their text |
| AP, mAP50-95 | Average precision, the area under the precision-recall curve; COCO averages it over IoU thresholds 0.50–0.95 |
| AMP | Automatic mixed precision: training in FP16 where safe |
| CER | Character error rate: Levenshtein edit distance ÷ ground-truth length |
| Containment | Share of box A's area that lies inside box B; used for plate ownership |
| Context crop | A stored plate crop with 25% margin; training jitters inside it, evaluation cuts tight + 5% |
| CTC | Connectionist temporal classification: loss and decoding that train a sequence reader from strings alone |
| CUDA graph | A captured sequence of GPU work replayed with a single launch |
| CUDA stream | An ordered GPU work queue; different streams run concurrently |
| DETR | Detection transformer: set prediction with one-to-one matching, no NMS |
| DINOv2 | Self-supervised vision transformer; RF-DETR's backbone |
| EMA | Exponential moving average of model weights during training |
| FP16, INT8 | Half-precision floating point; 8-bit integer arithmetic |
| Grouped split | Train/val/test split in which every image of one vehicle (plate text) stays in one split |
| IoU | Intersection over union of two boxes |
| Lane | In the pipeline: one thread with its own CUDA stream, TensorRT contexts and buffers |
| NMS | Non-maximum suppression: removes overlapping duplicate boxes after a dense detector |
| NVDEC / NVENC | The GPU's fixed-function video decoder / encoder |
| Pinned memory | Page-locked host memory the GPU can copy to and from asynchronously |
| Plate-averaged accuracy | Exact match per distinct plate, averaged over plates |
| Pseudo-label | A label proposed by a model (here PaddleOCR), accepted only with independent confirmation or human review |
| Stage 1 / stage 2 | Whole-frame car detection / plate detection on full-resolution car crops (same model) |
| TensorRT | NVIDIA's inference compiler and runtime |
| Tier | Auto-label quality class of an image: accept, review, reject |
| Vehicle passage | One car's appearance in the video: the unit of the video benchmark |
| WBF | Weighted boxes fusion: merges boxes of several models into score-weighted averages |
| WDDM | The Windows display driver model, under which GPU launches have a high CPU cost |
