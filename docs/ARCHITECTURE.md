# Architecture

Clean architecture in four layers. Dependencies point inwards only; `tests/test_architecture.py` fails
if a module imports an outer layer, if `domain`/`application` import anything beyond the standard
library and numpy, or if one module imports both torch and LightGBM.

```
interfaces  ──►  adapters  ──►  application  ──►  domain
(CLI, presets)   (files, LightGBM,  (use cases,      (windows, features,
                  PyTorch, CSV)      ports)           metric, folds)
```

## Data flow

```
data/raw/*.xlsx ──convert──► data/parquet/*.parquet
                                   │
             ParquetSessions.train(CropPlan)       ParquetSessions.test()
   guided segments ≥ 1.2 s → crops → centred      actions in sample order → centred
                                   │
                      Classifier.fit / predict_proba   (preset from interfaces/models.py)
                                   │
         cross_validate → runs/<run>/oof*.npy      fit_and_predict → runs/<run>/test.npy
                                   │                                │
                     compare / blend (macro F1, paired bootstrap)   submissions/<run>.csv
```

## Layers

### `aura/domain`: entities and pure rules (numpy only)

| Module | Contents |
|---|---|
| `errors.py` | `AuraError` and its subclasses `ConfigError`, `DataError`, `NotFittedError`, `RunError` |
| `labels.py` | `GESTURES` (column order of every probability matrix), `encode`, `decode` |
| `windows.py` | `Window` (EMG, IMU, t; shape-checked, identity-hashed), `centred` (the test preprocessing), `CropPlan` (+ `parse`) and `crop_segment` (where 1.4 s windows are cut), `WindowSet` (aligned fields, `require_labels`), `resample` |
| `features.py` | `FeatureConfig` groups (`emg_amplitude`, `emg_pattern`, `emg_time`, `imu`, `emg_cov`, `emg_cov_low`), `window_features`, `feature_names`, `log_covariance`, `standardise_within_groups` (whole-recording arm) |
| `decision.py` | `DecisionRule` protocol; `argmax` (calibration-free) and `balanced` (per-recording Sinkhorn, transductive); `DECISIONS` |
| `metric.py` | `macro_f1`, `per_class_f1`, `paired_bootstrap` over sessions and its adoption rule |
| `folds.py` | `session_folds`, `fold_of`: 7 session-disjoint folds, fixed seed |

### `aura/application`: use cases and ports

`ports.py`: `WindowSource`, `Classifier` (+ `ClassifierFactory`), `SubmissionSink`.

`crossval.py`: `cross_validate` (fit on other sessions' training crops, predict one fold's
evaluation windows), `CrossValidation` (scores per fold, session, class; `ran` mask for partial runs),
`fit_and_predict` (checks the probability shape), `write_submission`.

### `aura/adapters`: the outside world

| Module | Contents |
|---|---|
| `sessions.py` | `convert_xlsx`, `guided_segments`, `ParquetSessions` (the `WindowSource`) |
| `lgbm.py` | `LgbmClassifier` on hand-crafted features; `FeatureCache` (weak keys: each window featurised once per process) |
| `cnn.py` | `CnnClassifier`: residual 1-D CNN on the resampled window, amplitude-free input plus a log-RMS branch, gain and channel-rotation augmentation |
| `submission_csv.py` | `CsvSubmission` (sample header `action_id,gesture`, validation, atomic write) |
| `run_store.py` | `RunStore` and `OutOfFold`: `runs/<run>/{oof.npy, oof_labels.npy, oof_groups.npy, oof_ids.json, test.npy, meta.json}` |

### `aura/interfaces`: composition root

- `models.py`: `Preset` (abstract) with `LgbmPreset` and `CnnPreset`; `PRESETS`; `factory`. Adapters are
  imported inside `Preset.build` because torch and LightGBM segfault in one process.
- `cli.py`: `Workspace` (folders), one `Command` subclass per sub-command (`convert`, `cv`, `submit`,
  `blend`, `compare`), `main` returning the exit status.

## Errors

Deliberate failures raise a subclass of `aura.domain.errors.AuraError`, never a bare `assert`, so they
survive `python -O` and carry a message that names the fix. `main` prints them as one line on stderr and
exits with status 2; any other exception is a bug and keeps its traceback.

| Error | Raised when |
|---|---|
| `ConfigError` | an invalid crop position, weight, preset, temperature, feature selection |
| `DataError` | wrong array shapes, misaligned `WindowSet`, unknown labels, missing test actions, unreadable files |
| `NotFittedError` | `predict_proba` before `fit` |
| `RunError` | a run folder without OOF or test files, or two runs on different windows |

## Where new code goes

- A new model: an adapter implementing `Classifier`, plus presets in `interfaces/models.py`.
- A new feature group: a flag in `FeatureConfig` and its block in `window_features` and
  `feature_names` (the names test keeps them aligned).
- A new data view (other crops, filtering before windows): `CropPlan` or `ParquetSessions`; the
  test path must apply the same preprocessing.
- One-off analysis: `scripts/experiments/`, importing from `aura`.
