# Aura VR: calibration-free EMG gesture recognition

[![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)
![LightGBM 4.7](https://img.shields.io/badge/LightGBM-4.7-blue.svg)
![PyTorch 2.15](https://img.shields.io/badge/PyTorch-2.15-blue.svg)
![Tests](https://img.shields.io/badge/tests-60%20passing-brightgreen.svg)
[![DOI](https://img.shields.io/badge/DOI-10.34740%2FKAGGLE%2FW%2F129730-blue.svg)](https://doi.org/10.34740/kaggle/w/129730)

A personal entry to the Kaggle competition
[Aura: Calibration-Free EMG Challenge](https://www.kaggle.com/competitions/vr-calibration-free-emg-challenge-pieeg),
sponsored by PiEEG.
Solution write-up on Kaggle: https://www.kaggle.com/competitions/vr-calibration-free-emg-challenge-pieeg/writeups/trust-your-session-disjoint-cv (source: [docs/kaggle-writeup.md](docs/kaggle-writeup.md)).

## The task

| | |
|---|---|
| **Device** | Aura VR wristband: 8 EMG channels, 3-axis accelerometer, 3-axis gyroscope |
| **Input** | One 1.4 s window per action, each channel mean-centred |
| **Output** | One of six gestures: `rest`, `fist`, `open`, `pinch`, `point`, `thumb-up` |
| **Catch** | Test participants are absent from the 28 training sessions; no per-user calibration |
| **Metric** | Macro F1 over the six classes, 348 test actions |
| **Deadline** | 2026-12-01 00:00 UTC (closed; final private score 0.671) |

## Contents

- [Approach](#approach)
- [Results](#results)
- [Quick start](#quick-start)
- [Commands](#commands)
- [Validation](#validation)
- [Engineering](#engineering)
- [Repository layout](#repository-layout)
- [Documentation](#documentation)
- [Licences and data](#licences-and-data)
- [Citation](#citation)

## Approach

```
28 training sessions (3 min each, one fixed guided protocol)
  │  guided segments ≥ 1.2 s: 30 long rests + 30 gestures per session
  ▼
1.4 s crops at 0.3-0.7 of each segment, mean-centred per channel      (= test preprocessing)
  │
  ├─► hand-crafted features ─► LightGBM                                (best)
  │     EMG amplitude · amplitude-free EMG shape · time profile
  │     · IMU motion · log-covariance of the 8 EMG channels
  │
  └─► resampled raw window ─► residual 1-D CNN                         (weaker)
  ▼
class probabilities ─► arg-max per window ─► submission
                        (each window on its own, as in the host's live check on the device)
```

Three facts from the data shaped the pipeline (details in [docs/DATA.md](docs/DATA.md)):

1. **The test mix is known.** Each test file holds one action per long rest or gesture segment:
   about 50% rest and 10% per gesture.
2. **Test windows are centre cuts.** Their within-window activity profile matches crops from the
   segment centre (KS 0.08), not the start (0.22) or end (0.18). Validation scores centre crops, and
   training crops cluster around the centre.
3. **EMG and IMU are complementary.** EMG alone scores 0.49 and the IMU alone 0.48; together 0.59.

## Results

The competition closed on 2026-12-01 00:00 UTC. Private scores are final; the private rank was not yet
published when this was written.

| Run | CV macro F1 | Public LB | Private LB |
|---|---|---|---|
| LightGBM, crops at 0 / 0.5 / 1 | 0.547 | | |
| LightGBM, centre-heavy crops | 0.588 | | |
| + log-covariance features (`lgbm-cov`) | 0.617 | 0.563 | 0.612 |
| + sub-band covariances, 3 seeds (`lgbm-bands-x3`) | 0.635 | 0.542 | **0.700** |
| + per-channel gain augmentation, 3-booster bag (`bag-bands-gain4`) | 0.646 | 0.588 | 0.657 |
| **− EMG amplitude features (`bag-gain4-noamp`, final pick)** | **0.651** | 0.610 | 0.661 |
| − 20% most session-dependent features (`bag-gain4-noamp-ds2`) | 0.660 | 0.544 | 0.617 |
| `lgbm-cov` rebalanced to the protocol's class mix (prohibited, analysis only) | 0.717 | 0.716 | 0.656 |
| Public per-file pipeline, not our work (`public-csp-krr.csv`, final pick) | | 0.805 | **0.671** |

- **Final result: 0.671 private** (the better of the two picks). Our own model scored 0.661 private,
  0.010 from its CV of 0.651; the public per-file pipeline fell from 0.805 public to 0.671 private.
- **CV predicted the private score; the public leaderboard did not.** Across our seven submissions the
  public split (at most 288 scored actions) ranked them almost at random: the file with the worst public
  score of our own models (`lgbm-bands-x3`, 0.542) had the best private score (0.700), and the banned
  rebalancing that led publicly (0.716) scored 0.656 privately
  ([DESIGN 5.16](docs/DESIGN.md#516-final-scores-2026-12-01)).

- **Final picks** (2026-11-30, owner's decision): `bag-gain4-noamp.csv` (our model, per-window,
  live-capable) and `public-csp-krr.csv` (public 0.805), the output of a public pipeline we did not write.
- **Disclosure for `public-csp-krr.csv`**: produced by the public Kaggle notebook
  `ahmednourallah/aura-emg-public-pipeline` (run of 2026-11-30; renamed that evening to `ahmednourallah/0-805-aura-emg-honest-pipeline-why-your-cv-lies`, same code), which uses the Apache-2.0 source package
  `arsen123/aura-emg-batch-csp-source`. It uses per-file statistics of the test inputs (channel scaling,
  covariance whitening, rank normalisation, per-file source weights, same-file neighbour smoothing of
  predictions), which the host allows with disclosure; it cannot classify a single live window. No code
  from it is in this repository ([DESIGN 5.15](docs/DESIGN.md#515-the-public-per-file-pipeline-2026-11-30)).
- **CV tracks the leaderboard** to within about 0.06, but stops being a reliable guide below that:
  session-robust feature selection gained 0.009 in CV and lost 0.066 publicly
  ([DESIGN 5.14](docs/DESIGN.md#514-session-robust-feature-selection-cv-up-leaderboard-down-2026-11-26)).
- **The leaderboard top is not comparable.** Scores of 0.95-1.00 come from v1 test data and a
  train/test overlap; the host says such entries will be disqualified, and rebalancing to the
  protocol's class counts is forbidden ([docs/COMPETITION.md](docs/COMPETITION.md)).
- **Tried and dropped** (all measured, all in [docs/DESIGN.md](docs/DESIGN.md#4-results)): 1-D CNNs
  including the public notebooks' recipe (≤ 0.50), ExtraTrees and logistic blends, mains-free spectra,
  eigenvalue shares, channel-rotation copies, envelope-shape features, larger and smaller trees, more
  crops, more gain copies, per-recording covariance recentring, predicted hand-tracking values as
  features, per-window sampling-rate correction, per-session self-training.

## Quick start

```bash
uv venv --python 3.12 .venv
VIRTUAL_ENV=$PWD/.venv uv pip install -r requirements.txt -r requirements-dev.txt
VIRTUAL_ENV=$PWD/.venv uv pip install -e .

kaggle competitions download vr-calibration-free-emg-challenge-pieeg -p data/raw
(cd data/raw && unzip -q vr-calibration-free-emg-challenge-pieeg.zip)

.venv/bin/python -m aura convert                   # Excel -> parquet, once (~1 min)
.venv/bin/python -m aura cv --model bag-gain4-noamp       # cross-validate (~25 min on 4 threads)
.venv/bin/python -m aura submit --model bag-gain4-noamp   # writes submissions/bag-gain4-noamp.csv
```

## Commands

| Command | Purpose | Writes |
|---|---|---|
| `convert` | Convert the Excel files to parquet | `data/parquet/` |
| `cv --model M` | Session-disjoint cross-validation | `runs/<run>/oof*`, `meta.json` |
| `submit --model M` | Fit on all sessions, predict the test set | `runs/<run>/test.npy`, `submissions/<run>.csv` |
| `blend --runs a,b` | Average the probabilities of several runs | with `--out`: a run and a submission |
| `compare --base a --new b` | Paired bootstrap over sessions (the adoption rule) | |
| `train --model M` | Fit a LightGBM preset on all sessions and save it | `models/<run>/` |
| `predict --model-dir models/<run>` | Write the submission from saved weights | `submissions/<run>-saved.csv` |

Run each as `.venv/bin/python -m aura <command>`. Common options:

| Option | Meaning | Default |
|---|---|---|
| `--train-positions` | Where training crops are cut, as fractions of a segment's slack | `0.3,0.4,0.5,0.6,0.7` |
| `--eval-position` | Where the evaluation crop is cut | `0.5` |
| `--decision` | `argmax`; `balanced` is analysis-only (`cv`, `compare`) and refused for submissions | `argmax` |
| `--folds` | Run only these folds, for a quick look | all 7 |
| `--seed` | Model seed | `0` |

Presets (`--model`), defined in [aura/interfaces/models.py](aura/interfaces/models.py):

| Preset | Description |
|---|---|
| `bag-gain4-noamp` | Band covariances, no EMG amplitude features, 3 boosters, 4 gain copies (final model) |
| `bag-bands-gain4` | The same with EMG amplitude features |
| `lgbm-cov` | Default features + EMG log-covariance |
| `lgbm` | Default feature groups |
| `lgbm-cov2` | + covariance of the low band too |
| `lgbm-noamp`, `lgbm-emg`, `lgbm-imu` | Ablations: no EMG amplitude, EMG only, IMU only |
| `lgbm-groupz` | Features z-scored within each recording (transductive) |
| `lgbm-bands`, `bag-bands*` | Sub-band covariances; bagged, regularised and gain-augmented variants |
| `et-cov`, `lr-cov` | ExtraTrees and logistic regression on the same features |
| `cnn`, `cnn-shift1`, `cnn-emg`, `cnn-v2` | 1-D CNN; channel rotation; EMG only; full augmentation + subject-adversarial head |

## Validation

- **Groups.** The data has no participant id, so each session is a group: 7 folds of 4 sessions with a
  fixed seed. Sessions of one person in different folds would make CV optimistic; the leaderboard
  shows no sign of it.
- **Evaluation windows.** One centre crop per test-like segment: 1,679 windows (839 rest, 168 per gesture).
- **Adoption rule.** Paired bootstrap over sessions: the 95% interval of the gain must lie above zero,
  and more sessions must gain than lose.
- **Host rulings.** Rebalancing to the protocol's class counts is forbidden, so `balanced` is
  analysis-only and the CLI refuses it for submissions. Per-file normalisation (`lgbm-groupz`) is allowed
  with disclosure but cannot run in the host's live check, where each window is classified on its own.

## Engineering

- **Clean architecture.** Four layers (domain → application → adapters → interfaces). A test fails the
  build if a layer imports an outer one, or if the inner layers import anything but numpy.
- **Typed errors.** Every deliberate failure is an `AuraError` subclass (`ConfigError`, `DataError`,
  `NotFittedError`, `RunError`). The CLI prints it as one line and exits with status 2. There are no
  bare `assert`s in library code.
- **Validated data.** `Window` checks array shapes. `WindowSet` checks that its fields align.
  Submissions are validated and written atomically.
- **Reproducible runs.** Each run records its settings, scores and git commit in `runs/<run>/meta.json`.
  The folds never change.
- **Checks.** 58 tests (`pytest`) and `ruff` run before every commit.

## Repository layout

| Path | Contents |
|---|---|
| `aura/domain/` | Windows and crops, features, metric, folds, decision rules, errors (numpy only) |
| `aura/application/` | Ports, cross-validation, fit-and-predict |
| `aura/adapters/` | Parquet sessions, LightGBM, CNN (PyTorch), CSV, run store |
| `aura/interfaces/` | Presets, CLI |
| `scripts/experiments/` | One-off analyses (`crop_position.py`, `self_training.py`) |
| `tests/` | Unit tests, layer rule, data checks (skipped without data) |
| `docs/` | COMPETITION, DATA, ARCHITECTURE, DESIGN |
| `openspec/` | Specs (current behaviour) and changes (planned work) |
| `data/`, `runs/`, `submissions/`, `refs/` | Local only, never committed |

## Documentation

| Document | Contents |
|---|---|
| [docs/COMPETITION.md](docs/COMPETITION.md) | Task, metric, rules, deadlines, prize terms |
| [docs/DATA.md](docs/DATA.md) | Measured facts about the files, the protocol and the test |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Layers, ports, errors, where new code goes |
| [docs/DESIGN.md](docs/DESIGN.md) | Decisions and every result, failures included |
| [SOLUTION.md](SOLUTION.md) | Write-up of the final model as the rules require from winners |
| [docs/kaggle-writeup.md](docs/kaggle-writeup.md) | Source of the published Kaggle write-up; figures in `docs/figures/` |

## Licences and data

**Code**: MIT ([LICENSE](LICENSE)).

**Dependencies**:

| Package | Licence |
|---|---|
| numpy, pandas, scipy, scikit-learn | BSD-3-Clause |
| PyTorch | BSD-3-Clause |
| LightGBM | MIT |
| python-calamine | MIT |
| pyarrow | Apache-2.0 |

**External data and pretrained models**: none. Any such use must be disclosed in a public competition
discussion before the entry deadline.

**Competition data**:

- Use is limited to this competition (rules, section 6).
- It is never committed or uploaded; `data/`, `runs/` and `submissions/` are git-ignored.

## Citation

Kaggle solution write-up, DOI [10.34740/KAGGLE/W/129730](https://doi.org/10.34740/kaggle/w/129730):

```bibtex
@article{mukharbek_organokov_2026,
  title={Private 0.671: per-window LightGBM; session-disjoint CV beat the public LB},
  url={https://www.kaggle.com/w/129730},
  DOI={10.34740/KAGGLE/W/129730},
  journal={Kaggle},
  publisher={Kaggle},
  author={Mukharbek Organokov},
  year={2026}
}
```
