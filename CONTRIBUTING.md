# Contributing

These are the rules the code in this repository follows. They apply to any change.

## Workflow

1. Set up the environment you need ([docs/02-getting-started.md](docs/02-getting-started.md#environments)):
   `pip install -e ".[dev]"`.
2. Make the change in `src/anpr/` (logic) and, if needed, a thin CLI in `scripts/`.
3. Add or update tests in `tests/`.
4. Run the quality gate and make sure it passes:

   ```bash
   python -m ruff check src scripts tests
   python -m ruff format src scripts tests
   python -m pytest
   ```

5. Regenerate the documentation that is built from the code and the results:

   ```bash
   python scripts/build_api_docs.py      # docs/api/ from docstrings and argparse
   python scripts/build_report.py        # docs/report/ from results (after new runs)
   ```

6. If the change alters a design decision, add an ADR in `docs/adr/` (template in
   [docs/adr/README.md](docs/adr/README.md)) and update the relevant guide.
7. Add an entry to [CHANGELOG.md](CHANGELOG.md).

## Code standards

| Topic | Rule |
|---|---|
| Style | PEP 8 via ruff; line length 99; ruff formatter; imports sorted (isort rules) |
| Naming | `snake_case` functions and variables, `PascalCase` classes, `UPPER_CASE` module constants (pep8-naming rules) |
| Typing | Type hints on all public functions. Python 3.9 compatible: `from __future__ import annotations`; `typing.List` / `Optional` aliases are allowed |
| Docstrings | Google style, enforced by ruff `D`. Every module explains its purpose and the reasoning behind its design. Every public class and function has a summary line plus `Args` / `Returns` / `Raises` / `Attributes` where relevant, and an `Example` (doctest) where useful. Explain *why*, not only *what* |
| Constants | Module-level constants carry a `#:` comment (picked up by the reference generator) |
| Structure | Decisions are pure functions on plain data; I/O, models and GPUs stay in thin adapters; scripts only parse arguments and call the package |
| Configuration | Thresholds live in dataclasses with documented defaults, never as magic numbers in the code |
| Dependencies | Heavy frameworks (ultralytics, rfdetr, paddleocr, easyocr, tensorrt) are imported lazily inside the class that uses them |
| CLI | Every script has a module docstring with `Example:` and `Outputs:`, and every `argparse` option has a `help=` text |
| Data | `data/raw/` is read-only. Derived data is rebuilt by a script. Human decisions are stored as files under `data/review/` and re-applied idempotently |
| Third-party code | Vendored code stays byte-identical to upstream with its licence (`src/anpr/recognition/third_party/`, excluded from ruff) |
| Security | Load downloaded checkpoints with `torch.load(..., weights_only=True)` |

## Tests

- Test decisions with synthetic inputs (boxes, small arrays, tiny DataFrames). Unit tests
  must not need a GPU, model weights or the datasets.
- GPU tensor code is written device-agnostically and tested on CPU tensors.
- One test file per package module area (`tests/test_<area>.py`); test names describe the
  behaviour (`test_plate_kept_only_if_centre_inside_vehicle`).
- Models and full pipeline runs are validated by evaluation reports, which must be
  regenerated and checked after a change that affects them.

## Documentation

| What changed | Update |
|---|---|
| A public function, class or script option | its docstring / `help=`; then `build_api_docs.py` |
| Behaviour or results of a subsystem | the matching guide in `docs/` (01–11) |
| A design decision | a new ADR (do not rewrite an accepted one; supersede it) |
| New evaluation results | re-run the evaluation script, then `build_report.py`; quote numbers from the output files |
