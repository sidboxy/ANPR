# ANPR documentation

This folder documents the ANPR project: what it does, why it is designed this way, how to run
it, and what every part of the code does. It is organised the way most engineering teams
structure documentation (a "docs-as-code" layout):

| Kind | Purpose | Where |
|---|---|---|
| **Guides** | Explain the system and the reasoning behind it, one subsystem per page, in the order the work was done | `01-…` to `11-…` below |
| **Decision records (ADRs)** | One page per significant design decision: context, decision, alternatives, consequences | [`adr/`](adr/README.md) |
| **API reference** | Every module, class and function, generated from the code's docstrings | [`api/`](api/README.md) |
| **CLI reference** | Every script with its purpose and options, generated from `argparse` | [`api/cli.md`](api/cli.md) |
| **Design report** | The same content as an interactive page with charts, images and tables built from the result files | [`report/index.html`](report/index.html) |
| **Project files** | Contribution rules, change history | [`../CONTRIBUTING.md`](../CONTRIBUTING.md), [`../CHANGELOG.md`](../CHANGELOG.md) |

## Reading order

| # | Guide | Covers | Bosch brief item |
|---|---|---|---|
| 01 | [Overview](01-overview.md) | Problem, scope, results, the project story, requirement traceability | all |
| 02 | [Getting started](02-getting-started.md) | Environments, installation, running the pipeline, reproducing every result | 3, 5 |
| 03 | [Architecture](03-architecture.md) | Components, data flow, package structure, runtime view, interfaces | 4b, 6 |
| 04 | [Data](04-data.md) | Dataset search, auto-labelling, review, cleaning, splits, data analysis; OCR data and labels | 1, 4a |
| 05 | [Detection models](05-detection-models.md) | RF-DETR-S vs YOLO11s, training, whole-frame failure, two-stage inference | 2, 3, 4b |
| 06 | [OCR models](06-ocr-models.md) | EasyOCR, PaddleOCR, CRNN, SVTRv2-T; training recipe; selection | 2, 3, 4b |
| 07 | [Video pipeline](07-video-pipeline.md) | TensorRT, NVDEC, CUDA graphs, lanes, NVENC, OCR integration, throughput | 4c |
| 08 | [Tracking and voting](08-tracking-and-voting.md) | IoU tracker, plate ownership, weighted vote, plate-format rules | design |
| 09 | [Evaluation](09-evaluation.md) | Metrics and results: detector, OCR, end-to-end on an unseen video | 3, 4c |
| 10 | [Code quality and testing](10-code-quality-and-testing.md) | Standards, structure, tests, tooling, licences | 5 |
| 11 | [Limitations and roadmap](11-limitations-and-roadmap.md) | What the results do not show, and what comes next | - |
| - | [Glossary](glossary.md) | Terms and abbreviations | - |

## Conventions

- **Numbers come from files.** Each result quotes the file it was read from (`reports/…`,
  `results/…`, `runs/…`). The few measurements made only during development and not stored as
  files are marked *(dev)*.
- **Paths** are relative to the repository root.
- **Commands** run from the repository root. Each one names its environment, *(py3.9)* or *(py3.12)*;
  see [Getting started](02-getting-started.md#environments).
- **Generated pages** (`api/`, `report/`) are never edited by hand. Change the code or the data
  and re-run `python scripts/build_api_docs.py` or `python scripts/build_report.py`.
