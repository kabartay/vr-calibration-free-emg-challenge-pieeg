# Aura VR: calibration-free EMG gesture recognition

[![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)
![LightGBM 4.7](https://img.shields.io/badge/LightGBM-4.7-blue.svg)
![PyTorch 2.15](https://img.shields.io/badge/PyTorch-2.15-blue.svg)

A personal entry to the Kaggle competition
[Aura: Calibration-Free EMG Challenge](https://www.kaggle.com/competitions/vr-calibration-free-emg-challenge-pieeg)
(sponsor: PiEEG).

## The task

- **Device**: the Aura VR wearable band, with 8 EMG channels plus a 3-axis accelerometer and a 3-axis
  gyroscope.
- **Input**: one 1.4 s window per action, every channel mean-centred.
- **Output**: one of six gestures, `rest`, `fist`, `open`, `pinch`, `point` or `thumb-up`.
- **Catch**: the test people are absent from the 28 training sessions, so the model must work
  without per-user calibration.
- **Score**: macro F1 over the six classes on 348 test actions. Deadline 2026-12-01 00:00 UTC.

## Contents

- [Approach](#approach)
- [Results](#results)
- [Quick start](#quick-start)
- [Commands](#commands)
- [Validation](#validation)
- [Repository layout](#repository-layout)
- [Documentation](#documentation)
- [Licences and data](#licences-and-data)

## Approach

```
28 training sessions (3 min each, one fixed guided protocol)
  │  guided segments ≥ 1.2 s: 30 long rests + 30 gestures per session
  ▼
1.4 s crops at 0.3-0.7 of each segment, mean-centred per channel   (the test preprocessing)
  │
  ├─► hand-crafted features ─► LightGBM   (best)
  │     EMG amplitude · amplitude-free EMG pattern · time profile · IMU motion
  │     · log-covariance of the 8 EMG channels (tangent space)
  │
  └─► resampled raw window ─► residual 1-D CNN   (weaker, kept for blends)
  ▼
class probabilities
  │
  ├─► arg-max per window ──────────────────────► calibration-free submission
  └─► balanced per test file (transductive) ───► submission that must be disclosed
```

The data showed three facts that shaped the pipeline. Details are in [docs/DATA.md](docs/DATA.md) and
[docs/DESIGN.md](docs/DESIGN.md).

1. **Test mix.** Each test file holds 60 actions per session, one per long rest or gesture segment,
   so the test is about 50% rest and 10% per gesture.
2. **Centre cuts.** The test windows come from the centre of their segments. Their within-window
   activity profile matches centre crops (KS 0.08) far better than start or end crops (0.22 and 0.18).
   Validation scores centre crops, and training crops cluster around the centre.
3. **Two complementary sensors.** EMG alone scores 0.49, the IMU alone 0.48, and the two together
   0.59.

## Results

| Run | CV macro F1 | Public LB |
|---|---|---|
| LightGBM, crops at 0 / 0.5 / 1 | 0.547 | |
| LightGBM, centre-heavy crops | 0.588 | |
| **+ log-covariance features (`lgbm-cov`)** | **0.617** | **0.563** |
| `lgbm-cov` + per-file balanced decision | 0.717 | 0.716 |
| 1-D CNN | 0.482 | |

- **CV**: 7 session-disjoint folds, 1,679 centre windows.
- **CV predicts the leaderboard.** Both submissions landed within 0.06 of their CV scores.
- **Full log**: every run, including failures, is in the
  [results table](docs/DESIGN.md#4-results).

## Quick start

```bash
uv venv --python 3.12 .venv
VIRTUAL_ENV=$PWD/.venv uv pip install -r requirements.txt -r requirements-dev.txt
VIRTUAL_ENV=$PWD/.venv uv pip install -e .

kaggle competitions download vr-calibration-free-emg-challenge-pieeg -p data/raw
(cd data/raw && unzip -q vr-calibration-free-emg-challenge-pieeg.zip)

.venv/bin/python -m aura convert                 # Excel -> data/parquet (once, ~1 min)
.venv/bin/python -m aura cv --model lgbm-cov     # cross-validate (~4 min, 4 threads)
.venv/bin/python -m aura submit --model lgbm-cov # submissions/lgbm-cov.csv
```

## Commands

| Command | What it does | Writes |
|---|---|---|
| `python -m aura convert` | Converts the Excel files to parquet | `data/parquet/` |
| `python -m aura cv --model M` | Runs session-disjoint cross-validation | `runs/<run>/oof*.npy`, `meta.json` |
| `python -m aura submit --model M` | Fits on all sessions and predicts the test set | `runs/<run>/test.npy`, `submissions/<run>.csv` |
| `python -m aura blend --runs a,b` | Averages the probabilities of several runs | OOF score; with `--out`, a run and a submission |
| `python -m aura compare --base a --new b` | Runs a paired bootstrap over sessions (the adoption rule) | |

Common options:

- `--train-positions 0.3,0.4,0.5,0.6,0.7`: where training crops are cut (fractions of a segment's slack).
- `--eval-position 0.5`: where the evaluation crop is cut.
- `--folds 0`: a quick look at one fold.
- `--seed N`: the random seed.
- `--decision argmax|balanced`: how probabilities become labels.

Presets (`--model`) are defined in [aura/interfaces/models.py](aura/interfaces/models.py):

| Family | Presets |
|---|---|
| LightGBM | `lgbm`, `lgbm-cov`, `lgbm-cov2`, `lgbm-noamp`, `lgbm-emg`, `lgbm-imu`, `lgbm-groupz` |
| CNN | `cnn`, `cnn-shift1`, `cnn-emg` |

## Validation

- **Groups**: no participant id exists, so each session is a group: 7 folds of 4 sessions with a
  fixed seed. If one person recorded several sessions, CV would be optimistic. The leaderboard so
  far does not show it.
- **Evaluation windows**: one centre crop per test-like segment, 1,679 in all (839 rest and 168 per
  gesture).
- **Adoption rule**: a paired bootstrap over sessions. The 95% interval of the gain must be above zero
  and more sessions must gain than lose.
- **Transductive arms**: `--decision balanced` and `lgbm-groupz` use whole test files. The rules allow
  this only with disclosure, and it cannot run live on the device. These arms are measured and
  labelled, and they are never the default.

## Repository layout

| Path | Contents |
|---|---|
| `aura/domain/` | Windows and crops, features, metric, folds, decision rules (numpy only) |
| `aura/application/` | Ports, cross-validation, fit-and-predict |
| `aura/adapters/` | Parquet sessions, LightGBM, CNN (PyTorch), CSV, run store |
| `aura/interfaces/` | Presets, CLI |
| `scripts/experiments/` | One-off analyses (`crop_position.py`) |
| `tests/` | Unit tests, layer rule, data checks (skipped without data) |
| `docs/` | COMPETITION, DATA, ARCHITECTURE, DESIGN |
| `openspec/` | Specs (current behaviour) and changes (planned work) |
| `data/`, `runs/`, `submissions/`, `refs/` | Local only, never committed |

## Documentation

| Document | Contents |
|---|---|
| [docs/COMPETITION.md](docs/COMPETITION.md) | Task, metric, rules, deadlines, prize terms |
| [docs/DATA.md](docs/DATA.md) | Measured facts about the files, the protocol and the test |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Layers, ports, where new code goes |
| [docs/DESIGN.md](docs/DESIGN.md) | Decisions and every result, failures included |

## Licences and data

**Code**: MIT ([LICENSE](LICENSE)).

**Dependencies**:

| Package | Licence |
|---|---|
| numpy, pandas, scipy, scikit-learn | BSD-3-Clause |
| LightGBM | MIT |
| PyTorch | BSD-3-Clause (BSD-style) |
| pyarrow | Apache-2.0 |
| python-calamine | MIT |

**External data and pretrained models**: none. The rules require any such use to be disclosed in a
public discussion before the entry deadline.

**Competition data**:

- It may be used only for this competition (rules, section 6).
- It is never committed to this repository or uploaded anywhere.
- `data/`, `runs/` and `submissions/` are git-ignored.
