## Why

New repository for a seven-day competition. Before any modelling choice can be measured we need the data
in a fast format, training windows that look like the test actions, session-disjoint validation with the
competition metric, and a path to a valid submission, all behind the same layered structure as the other
Kaggle entries so models can be swapped per experiment.

## What Changes

- Package `aura` in four layers: `domain` (windows, crops, features, macro F1, paired bootstrap, folds),
  `application` (ports, cross-validation, fit-and-predict), `adapters` (parquet sessions, LightGBM, 1-D CNN,
  CSV, run store), `interfaces` (presets, CLI `python -m aura convert | cv | submit | blend | compare`).
- Excel files converted once to parquet.
- Training windows: 1.4 s crops of guided segments of at least 1.2 s, mean-centred like the test.
- Validation: 7 folds of 4 sessions; one evaluation window per segment; paired bootstrap over sessions.
- Diagnostic `scripts/experiments/crop_position.py` to locate the test windows inside their segments.
- First LightGBM and CNN baselines and a first submission file.

## Non-goals

- No tuning, ensembling or transductive normalisation yet (follow-up change `improve-cross-person-model`).
- No Kaggle submission without the owner's yes.

## Falsified by

Not a modelling change; rejected if the suite fails, if the CLI cannot write a 348-row submission in sample
order, or if the training windows do not reproduce the test's 60 actions per session.

## Cost

About 15 minutes of CPU for LightGBM cross-validation arms (4 threads), about 15 minutes of MPS per CNN
cross-validation; 59 MB parquet cache.
