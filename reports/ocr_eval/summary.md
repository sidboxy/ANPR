# OCR evaluation

Exact = % of plates read completely right; CER = character error rate (%). Scores are after plate post-processing (format correction + plate extraction); *all exact (raw)* is before it. *tall*: crops with height/width > 0.5 (tilted or two-row plates). *carlong plate-avg*: accuracy per plate averaged over plates (a car photographed 70 times counts once). Latency is per crop, batch 1, after warm-up.

| Model | Split | np1 exact | np1 CER | carlong exact | carlong plate-avg | carlong CER | tall exact | tall CER | all exact | all CER | all exact (raw) | ms/crop | Device |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CRNN from scratch (NP_1+CarLong) | test | 18.3 | 21.6 | 87.1 | 79.1 | 4.0 | 48.9 | 26.6 | 61.1 | 11.5 | 61.1 | 5.1 | GPU |
| EasyOCR | test | 12.1 | 38.9 | 4.0 | 8.2 | 33.0 | 6.7 | 52.7 | 7.1 | 35.5 | 5.7 | 23.2 | GPU |
| PaddleOCR (det+rec) | test | 48.0 | 18.2 | 93.3 | 93.3 | 3.1 | 73.3 | 17.5 | 76.2 | 9.5 | 74.4 | 113.5 | CPU |
| PaddleOCR (rec) | test | 33.3 | 26.2 | 91.1 | 90.5 | 1.3 | 24.4 | 47.6 | 69.3 | 11.9 | 63.4 | 74.1 | CPU |
| SVTRv2-T (zero-shot) | test | 46.2 | 13.6 | 96.0 | 92.7 | 0.8 | 57.8 | 23.3 | 77.1 | 6.2 | 74.2 | 7.6 | GPU |
| SVTRv2-T fine-tuned (NP_1+CarLong) | test | 79.5 | 3.5 | 99.3 | 98.4 | 0.1 | 68.9 | 8.1 | 91.8 | 1.5 | 91.8 | 8.3 | GPU |
| SVTRv2-T fine-tuned (NP_1+CarLong) TensorRT FP16 | test | 79.5 | 3.4 | 99.3 | 98.4 | 0.1 | 68.9 | 8.1 | 91.8 | 1.5 | 91.8 | 2.2 | GPU |
| SVTRv2-T fine-tuned (NP_1 only) | test | 76.9 | 4.0 | 96.2 | 96.6 | 0.6 | 66.7 | 10.1 | 88.9 | 2.1 | 87.4 | 7.2 | GPU |
