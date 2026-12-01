# Working rules for this repository

Personal Kaggle entry (not Finkele work). Repository, docs and chat are in English.

## Read first

- `docs/COMPETITION.md` (rules, metric, deadline), `docs/DATA.md` (measured data facts),
  `docs/ARCHITECTURE.md` (layers, ports, where code goes), `docs/DESIGN.md` (decisions and every result,
  failures included).
- `openspec/specs/` is current behaviour; `openspec/changes/` is open work. Count open tasks with the
  command in `openspec/README.md`.

## Competition essentials

- CLOSED 2026-12-01 00:00 UTC (final private 0.671, DESIGN 5.16). Metric macro F1 over six gestures. CSV upload, no notebook.
- 5 submissions a day, 2 final picks. Ask the owner before every Kaggle submission unless told to submit freely.
- Test windows are 1.4 s cut from the CENTRE of each guided segment (DESIGN 2026-11-24): evaluate on
  `--eval-position 0.5`.
- Never use as inputs: session/file numbers, `label*`, `optical_*`, `handedness`, finger-curl columns,
  `roll`/`pitch`/`yaw`. Per-file normalisation is allowed with disclosure but fails the live check;
  never adopt it without the owner's yes.
- Host rulings (COMPETITION.md, read the forum before deciding anything): NO class counts, proportions,
  rebalancing or priors (so `--decision balanced` is analysis-only; the CLI refuses it for submissions);
  no v1 data; no window length / sample count cues; per-file normalisation allowed with disclosure.
  The live check classifies each 1.4 s window independently: optimise the arg-max `cv_macro_f1`.
- test_3 contains training session 23 verbatim; the host excludes those 60 actions from scoring. Never use
  or even identify the overlap.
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
- Remote github.com/kabartay/vr-calibration-free-emg-challenge-pieeg is PUBLIC since 2026-11-30 22:39 UTC
  (owner's decision, after the checklist below passed on files and full history). Keep it that way: never
  commit anything derived from the competition data.
- Code licence: MIT (`LICENSE`).

## Publication checklist (passed 2026-11-30 before going public; keep it true)

1. `git ls-files` lists only code, docs, openspec, requirements and config: no `data/`, `runs/`, `models/`,
   `submissions/`, `refs/` or `logs/` (checked clean on 2026-11-26).
2. No raw signal rows or per-window values in docs (aggregate statistics only).
3. The notebook review in DESIGN 5.10 names public notebooks only; nothing from them is copied.
4. Weights in `models/` stay private: they are derived from the competition data and are delivered to
   the host only if asked.
