# 10 · Code quality and testing

Bosch brief: **5. code quality**: PEP 8, docstrings, modular design, clean code, test cases.
Day-to-day rules for contributors are in [CONTRIBUTING](../CONTRIBUTING.md).

## 1. Summary

| Check | Status (29 Nov 2026) | How to verify |
|---|---|---|
| PEP 8 and lint (ruff: `E W F I N D B UP`) | 0 findings | `python -m ruff check src scripts tests` |
| Formatting (ruff format, line length 99) | 92 files formatted | `python -m ruff format --check src scripts tests` |
| Docstrings (Google convention, enforced by ruff `D`) | Every module, and 220 of 220 public classes and functions | `ruff check`; the generated [API reference](api/README.md) |
| CLI help | Every option of every script has a help text | `python scripts/<name>.py --help`; [CLI reference](api/cli.md) |
| Tests | 194 collected: 193 passed, 1 skipped | `python -m pytest` |
| Package size | about 7,600 lines in `src/anpr`, about 5,200 in `scripts` | - |

## 2. Design principles

| Principle | How it shows in the code |
|---|---|
| **Installable package, thin scripts** | `src/` layout installed with `pip install -e .`. Each script only parses arguments, resolves paths and calls the package |
| **Pure decisions, separate I/O** | Fusion, tiering, plate ownership, splitting, cleaning, label decisions, voting, tracking and benchmark scoring are pure functions on plain data |
| **One interface per role** | Detectors: `predict(image, conf) -> [Prediction]`. Recognisers: `recognize(crops) -> [EngineReading]`. One evaluation script serves all implementations ([03](03-architecture.md#3-interfaces-that-make-components-interchangeable)) |
| **Configuration as dataclasses** | `TierConfig`, `CleanConfig`, `TwoStageConfig`, `PipelineConfig`, `AugmentConfig`: every threshold has one documented home and a default |
| **Lazy framework imports** | Ultralytics, RF-DETR, PaddleOCR, EasyOCR and TensorRT are imported inside the classes that use them, so the package works in both environments and the encoder process starts without CUDA |
| **Reproducible and idempotent** | Fixed seeds. Read-only raw data. Every derived folder rebuilt by a script. Human decisions stored as data and re-applied from pristine backups. Prediction caches |
| **Explicit data contracts** | Manifests with documented columns; TensorRT engines ship a JSON sidecar describing input size, normalisation, classes and batch range |
| **Evidence over assertion** | Every evaluation writes CSV/JSON plus a Markdown summary; the docs and report quote those files |
| **Vendored code kept pristine** | OpenOCR's SVTRv2 code sits unmodified under `recognition/third_party/openocr` with its licence, excluded from linting |

## 3. Documentation standards

| Level | Standard | Where |
|---|---|---|
| Module | Docstring: purpose, the design reasoning ("why"), and the contract with neighbouring modules | top of every `.py` file |
| Class / function | Google-style docstring: summary line; `Args`, `Returns`, `Raises`, `Attributes`; `Example` with doctest where useful | every public member |
| Script | Docstring with purpose, `Example:` commands and `Outputs:`; `help=` on every option | `scripts/*.py` |
| Constants | `#:` comment above module-level constants (picked up by the reference generator) | e.g. `plate_text.py`, `train_ocr.py` |
| Decisions | Architecture Decision Records | [`docs/adr/`](adr/README.md) |
| Reference | Generated, never hand-written | `python scripts/build_api_docs.py` → [`docs/api/`](api/README.md) |

Example of the docstring style used throughout (`anpr.data.plate_text.extract_plate`):

```python
def extract_plate(text: str, region: str) -> str:
    """Post-process an OCR reading into the most plausible plate string of ``region``.

    1. The normalised reading if it is a valid plate.
    2. Else its format-corrected version (VN, GB: see :func:`correct_plate_for`) if valid.
    ...

    Example:
        >>> extract_plate("MH01AL9693AUTOHANGAR", "IN")
        'MH01AL9693'
    """
```

## 4. Tests

`tests/` uses pytest. Most tests use synthetic boxes, images and tensors, so they run without
a GPU, model weights or the datasets. GPU code (`gpu_ops`) is exercised on CPU tensors.

| Test file | Tests | Covers |
|---|---:|---|
| `test_ocr_data.py` | 23 | Context/eval crops, augmentation bounds, balanced sampling, review merge, near-duplicates, corrections, grouped OCR split, label decisions |
| `test_tracking.py` | 16 | IoU tracker (matching, velocity, gaps, retirement), plate ownership, voting, merge by plate |
| `test_geometry.py` | 11 | IoU, containment, clipping, scaling, WBF (one box per model, class-agnostic, scores) |
| `test_ocr_models.py` | 11 | CTC codec, CRNN and SVTRv2 shapes, pretrained head mapping equals OpenOCR |
| `test_clean.py` | 10 | Remove/paint rules, protection of main car and plate, duplicates, modes |
| `test_analysis.py` | 9 | EDA tables |
| `test_review.py` | 9 | Grouping by vehicle, suggested class, idempotent apply, relabelling |
| `test_voc_and_yolo.py` | 9 | VOC parsing, image pairing (double extensions, case), YOLO I/O, size reconciliation |
| `test_autolabel.py` | 8 | Owner selection, every tier rule |
| `test_gpu_ops.py` | 6 | NV12→RGB, resize/normalise, `bilinear_crops` equals `cv2.resize` |
| `test_ocr_eval.py` | 6 | Slices, raw vs post-processed scoring, reports |
| `test_video_benchmark.py` | 6 | GT building, track mapping, scoring, method comparison |
| `test_video_inference.py` | 6 | Output size, statistics, summary merge |
| `test_gpu_pipeline.py` | 5 | Crop selection, plate collection, ROI snapping, OCR input fill |
| `test_metrics.py` | 5 | COCO metrics wiring, threshold P/R/F1, image recall |
| `test_plate_text.py` | 5 | Normalisation, IN/VN/GB validation and correction, extraction |
| `test_two_stage.py` | 5 | Padded crops, plate-inside-car, de-duplication, stage-1 source |
| `test_subset.py` | 4 | Single-class subset, re-indexing |
| `test_split.py` | 3 | Determinism, no group in two splits, ratios |
| `test_coco_export.py` | 2 | COCO JSON structure, ids from 1 |

159 test functions, which expand to 194 cases through parametrisation. Model training and full
video runs are validated by their evaluation reports ([09](09-evaluation.md)), not by unit tests.

## 5. Tooling configuration

`pyproject.toml`:

```toml
[tool.ruff]
line-length = 99
target-version = "py39"
extend-exclude = ["src/anpr/recognition/third_party"]

[tool.ruff.lint]
select = ["E", "W", "F", "I", "N", "D", "B", "UP"]   # PEP 8, pyflakes, isort, naming, docstrings, bugbear, pyupgrade
ignore = ["D105", "D107", "UP006", "UP007", "UP035", "UP045"]  # typing aliases kept for Python 3.9

[tool.ruff.lint.pydocstyle]
convention = "google"

[tool.pytest.ini_options]
pythonpath = ["src"]
testpaths = ["tests"]
```

## 6. Licences

| Component | Licence | Use | Note |
|---|---|---|---|
| Project code | own work | everything in `src/`, `scripts/`, `tests/` | - |
| RF-DETR (code + COCO weights) | Apache-2.0 | deployed detector | permissive |
| OpenOCR / SVTRv2 code | Apache-2.0 | vendored recogniser | permissive |
| SVTRv2 English weights | trained on Union14M-L (17 public datasets) | fine-tuning start point | training-data terms unverified; a product would verify them or retrain on licence-clean data |
| Ultralytics YOLO11 / RT-DETR | AGPL-3.0 | baseline, offline labelling | not in the deployed path |
| PaddleOCR, EasyOCR | Apache-2.0 | baselines, pseudo-labels | permissive |
| NP_1 | **to be confirmed** | detection + OCR | decides commercial use of every model trained on it |
| CarLongPlate (Roboflow archive) | unverified | OCR | verify before product use |
| Test video | third-party footage | evaluation only, not redistributed | - |
