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
| `labels.py` | `GESTURES` (column order of every probability matrix), `encode`, `decode` |
| `windows.py` | `Window` (EMG, IMU, t), `centred` (the test preprocessing), `CropPlan` and `crop_segment` (where 1.4 s windows are cut), `WindowSet`, `resample` |
| `features.py` | `FeatureConfig` groups (`emg_amplitude`, `emg_pattern`, `emg_time`, `imu`), `window_features`, `feature_names`, `standardise_within_groups` (whole-recording arm) |
| `metric.py` | `macro_f1`, `per_class_f1`, `paired_bootstrap` over sessions and its adoption rule |
| `folds.py` | `session_folds`, `fold_of`: 7 session-disjoint folds, fixed seed |

### `aura/application`: use cases and ports

`ports.py`: `WindowSource`, `Classifier` (+ `ClassifierFactory`), `SubmissionSink`.

`crossval.py`: `cross_validate` (fit on other sessions' training crops, predict one fold's
evaluation windows), `CrossValidation` (scores per fold, session, class), `fit_and_predict`,
`write_submission`.

### `aura/adapters`: the outside world

| Module | Contents |
|---|---|
| `sessions.py` | `convert_xlsx`, `guided_segments`, `ParquetSessions` (the `WindowSource`) |
| `lgbm.py` | `LgbmClassifier` on hand-crafted features, per-process feature cache |
| `cnn.py` | `CnnClassifier`: residual 1-D CNN on the resampled window, amplitude-free input plus a log-RMS branch, gain and channel-rotation augmentation |
| `submission_csv.py` | `CsvSubmission` (sample header `action_id,gesture`, validation) |
| `run_store.py` | `RunStore`: `runs/<run>/{oof.npy, oof_labels.npy, oof_groups.npy, oof_ids.json, test.npy, meta.json}` |

### `aura/interfaces`: composition root

- `models.py`: `PRESETS`, the named configurations. Adapters are imported inside the presets because
  torch and LightGBM segfault in one process.
- `cli.py`: `convert`, `cv`, `submit`, `blend`, `compare`.

## Where new code goes

- A new model: an adapter implementing `Classifier`, plus presets in `interfaces/models.py`.
- A new feature group: a flag in `FeatureConfig` and its block in `window_features` and
  `feature_names` (the names test keeps them aligned).
- A new data view (other crops, filtering before windows): `CropPlan` or `ParquetSessions`; the
  test path must apply the same preprocessing.
- One-off analysis: `scripts/experiments/`, importing from `aura`.
