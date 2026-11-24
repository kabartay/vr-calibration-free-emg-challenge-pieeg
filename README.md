# Aura VR: calibration-free EMG gesture recognition

[![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)

A personal entry to the Kaggle competition
[Aura: Calibration-Free EMG Challenge](https://www.kaggle.com/competitions/vr-calibration-free-emg-challenge-pieeg).

A person wears the Aura VR band (8 EMG channels, accelerometer, gyroscope) and makes one of six hand
gestures: `rest`, `fist`, `open`, `pinch`, `point`, `thumb-up`. From a 1.4 s window of the signals,
predict the gesture, for people the model has never seen. Score: macro F1 over the six classes.

## Contents

- [Approach](#approach)
- [Status and results](#status-and-results)
- [Quick start](#quick-start)
- [Commands](#commands)
- [Validation](#validation)
- [Repository layout](#repository-layout)
- [Documentation](#documentation)
- [Licences and data](#licences-and-data)

## Approach

```
28 training sessions (3 min each, fixed guided protocol)
  │  guided segments ≥ 1.2 s: 30 long rests + 30 gestures per session
  ▼
1.4 s crops, mean-centred per channel  (exactly the test preprocessing)
  │
  ├─► hand-crafted features ─► LightGBM          (EMG amplitude, amplitude-free EMG pattern,
  │                                               time profile, IMU motion)
  └─► resampled raw window ─► residual 1-D CNN   (EMG divided by its RMS + log-RMS branch)
  ▼
class probabilities ─► arg-max ─► submission.csv
```

Two facts measured from the data shape the pipeline (details in [docs/DATA.md](docs/DATA.md) and
[docs/DESIGN.md](docs/DESIGN.md)):

1. Each test file holds 60 actions per session, one per long rest or gesture segment, so the test is
   about 50% rest.
2. The test windows are cut from the **centre** of their segments: the within-window activity profile
   of the test matches centre crops (KS 0.08) far better than start or end crops (0.22, 0.18).
   Validation therefore scores centre crops.

## Status and results

Cross-validated macro F1 (7 session-disjoint folds, centre windows); the full table is in
[docs/DESIGN.md](docs/DESIGN.md#4-results).

| Run | Macro F1 | With per-file balancing |
|---|---|---|
| LightGBM, all features, crops 0/0.5/1 | 0.5465 | 0.618 |
| LightGBM, all features, centre-heavy crops | 0.5876 | 0.679 |
| + log-covariance features (`lgbm-cov`, current best) | **0.6169** | 0.717 |
| 1-D CNN | 0.4823 | 0.515 |

No Kaggle submission yet.

## Quick start

```bash
uv venv --python 3.12 .venv
VIRTUAL_ENV=$PWD/.venv uv pip install -r requirements.txt -r requirements-dev.txt
VIRTUAL_ENV=$PWD/.venv uv pip install -e .

kaggle competitions download vr-calibration-free-emg-challenge-pieeg -p data/raw
(cd data/raw && unzip -q vr-calibration-free-emg-challenge-pieeg.zip)
.venv/bin/python -m aura convert            # Excel -> data/parquet (once)
.venv/bin/python -m aura cv --model lgbm    # cross-validate
.venv/bin/python -m aura submit --model lgbm  # submissions/lgbm.csv
```

## Commands

| Command | What it does |
|---|---|
| `python -m aura convert` | Excel files to parquet |
| `python -m aura cv --model M [--train-positions 0,0.5,1] [--eval-position 0.5] [--folds 0]` | Session-disjoint CV; `runs/<run>/oof*.npy`, `meta.json` |
| `python -m aura submit --model M [--decision argmax\|balanced]` | Fit on all sessions; `runs/<run>/test.npy`, `submissions/<run>.csv` |
| `python -m aura blend --runs a,b [--weights] [--out name]` | Average probabilities; OOF score and optional submission |
| `python -m aura compare --base a --new b` | Paired bootstrap over sessions (the adoption rule) |

Presets (`--model`): `lgbm`, `lgbm-noamp`, `lgbm-emg`, `lgbm-imu`, `lgbm-groupz`, `cnn`, `cnn-shift1`,
`cnn-emg` ([aura/interfaces/models.py](aura/interfaces/models.py)).

## Validation

- **Groups**: no participant id exists, so each session is a group; 7 folds of 4 sessions, fixed seed.
  If a person recorded several sessions, CV is optimistic.
- **Evaluation windows**: one centre crop per test-like segment, 1,679 in all (839 rest, 168 per gesture).
- **Adoption**: paired bootstrap over sessions; the 95% interval of the gain above zero and more
  sessions gaining than losing.
- **Transductive arms** (`--decision balanced`, `lgbm-groupz`) use whole test files. The rules allow
  them with disclosure, but they cannot run live on the device; they are measured and labelled, never
  the default.

## Repository layout

```
aura/
  domain/        windows and crops, features, metric, folds, decision rules (numpy only)
  application/   ports, cross-validation, fit-and-predict
  adapters/      parquet sessions, LightGBM, CNN (PyTorch), CSV, run store
  interfaces/    presets, CLI
scripts/experiments/   one-off analyses (crop_position.py)
tests/                 unit tests, layer rule, data checks (skipped without data)
docs/                  COMPETITION, DATA, ARCHITECTURE, DESIGN
openspec/              specs (current behaviour) and changes (planned work)
data/ runs/ submissions/ refs/   local only, never committed
```

## Documentation

- [docs/COMPETITION.md](docs/COMPETITION.md): task, metric, rules, deadlines, prize terms.
- [docs/DATA.md](docs/DATA.md): measured facts about the files, the protocol and the test.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): layers and where code goes.
- [docs/DESIGN.md](docs/DESIGN.md): decisions and every result.

## Licences and data

Code: MIT. Dependencies: numpy, pandas, scikit-learn, scipy (BSD); LightGBM, python-calamine (MIT);
PyTorch (BSD-style); pyarrow (Apache-2.0). No external data or pretrained models.

The competition data may be used only for this competition and is never committed here.
