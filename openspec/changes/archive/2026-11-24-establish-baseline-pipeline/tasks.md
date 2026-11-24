## 1. Layers

- [x] 1.1 Domain: labels, windows and crops, features, metric, folds. Verify: `pytest tests/domain` (passed)
- [x] 1.2 Application: ports, cross_validate, fit_and_predict, write_submission. Verify: `pytest` (passed)
- [x] 1.3 Adapters: parquet sessions, LightGBM, CNN, CSV, run store. Verify: `pytest tests/adapters` (passed, data tests included)
- [x] 1.4 Interfaces: presets with lazy adapter imports (torch + LightGBM segfault together, MEASURED 2026-11-24), CLI. Verify: `python -m aura cv --model lgbm --folds 0` (ran, 19 s)
- [x] 1.5 Layer rule test. Verify: `pytest tests/test_architecture.py` (passed)

## 2. Checks on real data

- [x] 2.1 60 test-like segments per session (59 in session 25); 839 rest and 168 per gesture (MEASURED, test_sessions)
- [x] 2.2 Test reads as 348 actions in sample order, files 60/58/110/60/60, all shorter than 1.4 s (MEASURED, test_sessions)
- [x] 2.3 Test windows are centre cuts: crop position 0.5 gives mean KS 0.080 on six profile features vs 0.218 at 0.0 and 0.177 at 1.0 (MEASURED, `scripts/experiments/crop_position.py`)

## 3. Baselines

- [x] 3.1 LightGBM, training crops 0/0.5/1, centre evaluation: 0.5465 (MEASURED, `lgbm`). Verify: `python -m aura cv --model lgbm`
- [x] 3.2 Training crop positions: c5 0.5876, w5 0.5618, c1 0.5443 (MEASURED); c5 adopted. Verify: `python -m aura compare --base lgbm --new lgbm-c5`
- [x] 3.3 CNN baseline: 0.4823 with 7 crops (MEASURED, `cnn-c7`). Verify: `python -m aura cv --model cnn --run cnn-c7 ...`
- [x] 3.4 First submission file written: submissions/lgbm-cov.csv, 348 rows in sample order (MEASURED). Verify: `python -m aura submit --model lgbm-cov`

## 4. Docs

- [x] 4.1 docs/COMPETITION.md, docs/DATA.md, docs/ARCHITECTURE.md written
- [x] 4.2 docs/DESIGN.md decisions and results table; README
- [x] 4.3 `.venv/bin/ruff check aura tests scripts` clean
