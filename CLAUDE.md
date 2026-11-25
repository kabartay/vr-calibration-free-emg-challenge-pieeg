# Working rules for this repository

Personal Kaggle entry (not Finkele work). Repository, docs and chat are in English.

## Read first

- `docs/COMPETITION.md` (rules, metric, deadline), `docs/DATA.md` (measured data facts),
  `docs/ARCHITECTURE.md` (layers, ports, where code goes), `docs/DESIGN.md` (decisions and every result,
  failures included).
- `openspec/specs/` is current behaviour; `openspec/changes/` is open work. Count open tasks with the
  command in `openspec/README.md`.

## Competition essentials

- Final deadline 2026-12-01 00:00 UTC. Metric macro F1 over six gestures. CSV upload, no notebook.
- 5 submissions a day, 2 final picks. Ask the owner before every Kaggle submission unless told to submit freely.
- Test windows are 1.4 s cut from the CENTRE of each guided segment (DESIGN 2026-11-24): evaluate on
  `--eval-position 0.5`.
- Never use as inputs: session/file numbers, `label*`, `optical_*`, `handedness`, finger-curl columns,
  `roll`/`pitch`/`yaw`. Whole-recording statistics (per-file normalisation) are allowed but must be
  disclosed and would fail the live check; never adopt them without the owner's yes.
- Final picks (owner, 2026-11-25): one arg-max (calibration-free) file and one per-file balanced file. The
  balanced one must be disclosed in the winner write-up.
- LEAK: test_3 contains training session 23 verbatim (DESIGN 5.8). Never look up or use those labels; any
  matching code stays out of the pipeline.
- External data or pretrained models must be disclosed in a public discussion before the entry deadline.
- Competition data: competition use only. Never commit it or upload it anywhere.

## Code

- Clean architecture: domain <- application <- adapters <- interfaces; `tests/test_architecture.py` enforces it.
  New models are adapters implementing `Classifier`, wired as presets in `aura/interfaces/models.py`.
- torch and LightGBM must never load in one process (segfault). Presets import adapters lazily.
- Run tools with `.venv/bin/python` (Python 3.12; `uv pip install -r requirements.txt -r requirements-dev.txt`
  then `uv pip install -e .`). `.venv/bin/python -m pytest -q` and `.venv/bin/ruff check aura tests scripts`
  before every commit.
- New code gets type hints and docstrings.
- Every run writes `runs/<run>/` (oof, test, meta.json) on the fixed folds in `aura/domain/folds.py`; never
  change the fold seed. Record every run, adopted or not, in the results table of `docs/DESIGN.md`.
- Adoption rule: paired bootstrap over sessions (`python -m aura compare`), CI above zero and more sessions
  gaining than losing. With 6 windows per gesture per session, session scores are noisy.

## Process

- Non-trivial work is an OpenSpec change: proposal (Why / What Changes / Non-goals / Falsified by / Cost),
  tasks with verify commands, spec delta; `openspec validate <slug> --strict`, archive when done.
- Analysis scripts go in `scripts/experiments/`. Public notebooks and downloaded code are read as text only.

## Machine

- The Mac is shared with a 24/7 pipeline and other sessions. Check `uptime` and `memory_pressure` before
  heavy jobs; LightGBM uses 4 threads. The CNN trains on MPS (about 2 minutes a fold).
- Kaggle GPU or paid GPU: not needed so far; ask before using either.

## Git

- Author `mukharbek.organokov@gmail.com`. No Claude or AI attribution trailers.
- Remote github.com/kabartay/vr-calibration-free-emg-challenge-pieeg is PRIVATE until the competition ends
  (rules forbid private sharing of code outside a team). The owner makes it public later; before that,
  check nothing derived from the competition data is tracked.
- Code licence: MIT (`LICENSE`).
