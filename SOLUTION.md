# Solution write-up

The description the competition rules (section 9) require from prize winners. It covers the submitted
model `bag-gain4-noamp` (public LB 0.610, 7-fold session-disjoint CV 0.651), our final pick. The other
final pick, `public-csp-krr.csv` (public 0.805), is the output of a public pipeline we did not write
(credited in README and DESIGN 5.15); this write-up does not describe it. Section 9 keeps our earlier
second pick `bag-bands-gain4` for reference.

## 1. Summary

A LightGBM classifier on hand-crafted features of each 1.4 s window. Every window is classified on its own:
no calibration, no per-file statistics, no test-time adaptation, no external data or pretrained models.
Training windows are augmented with random per-channel EMG gains to mimic a new wearer's electrode
contact; absolute EMG amplitude features are left out for the same reason.

## 2. Inputs and preprocessing

- **Inputs used**: `ch1`-`ch8` (EMG), `ax ay az gx gy gz` (IMU). Not used: `t` as a feature, `emg_new`,
  `imu_new`, any annotation-derived column, `roll pitch yaw`, file or session numbers.
- **Window**: the rows of one action (at most 1.4 s); every channel mean-centred, exactly as in the v2
  test files (`aura.domain.windows.centred`).
- **EMG high-pass**: subtract a centred 9-row moving average (≈25 Hz at the ~225 rows/s of the device).
- **Training windows**: from each guided segment of at least 1.2 s (30 long rests and 30 gestures per
  session), five 1.4 s crops at 0.3, 0.4, 0.5, 0.6, 0.7 of the segment's slack. The test windows match
  centre cuts (DESIGN 5.1).
- **Augmentation**: each training window plus 4 copies with every EMG channel multiplied by
  exp(N(0, 0.3)); copies are deterministic per window id.

## 3. Features (per window, numpy only: `aura/domain/features.py`)

| Group | Content |
|---|---|
| EMG pattern | RMS share per channel, log-ratio to the mean log RMS, 28 inter-channel correlations, zero crossings and slope-sign changes (amplitude-relative dead band), Hjorth mobility and complexity, median frequency, 5 spectral band shares |
| EMG time profile | log RMS of each quarter relative to the window, RMS share per channel in the first and last quarter |
| IMU | log std, log range, log mean absolute difference, half-window mean change per axis; accelerometer and gyroscope norm statistics; gyroscope quarter profile |
| EMG covariance | log-Euclidean tangent vector (matrix logarithm, upper triangle) of the trace-normalised 8×8 covariance of the high-passed window, of the 10-30, 30-45 and 70-112 Hz bands (45-70 Hz holds mains hum) and of each window half: 6 × 36 values |

No amplitude features (log RMS, MAV, waveform length) are used: they depend on the wearer.

## 4. Model and training

- LightGBM 4.7 multiclass, 400 rounds, learning rate 0.03, 15 leaves, min 20 samples per leaf, feature
  fraction 0.5, bagging 0.8, L2 1.0; class weights inversely proportional to class frequency.
- Three boosters with seeds 0, 1, 2, probabilities averaged; prediction is the arg-max.
- Train: `python -m aura train --model bag-gain4-noamp` (writes `models/bag-gain4-noamp/`).
- Predict: `python -m aura predict --model-dir models/bag-gain4-noamp`.
- Single window (live use): `aura.application.predictor.GesturePredictor(LgbmClassifier.load(folder)).predict(emg, imu)`.

## 5. Validation

- 7 folds of 4 sessions (session = training file; no participant id exists), fixed seed 20261124.
- One centre crop per test-like segment is scored: 1,679 windows.
- Changes are adopted on a paired bootstrap over sessions (DESIGN section 3). Every experiment, including
  rejected ones, is in `docs/DESIGN.md`.

## 6. Environment, hardware and time

- Python 3.12; pinned packages in `requirements.txt`.
- Measured 2026-11-25 on an Apple M3 Max, 4 CPU threads, on a shared busy machine: training on all 28
  sessions (8,395 windows, ×5 with the gain copies, 3 boosters) took 299 s including feature
  extraction; prediction of the 348 test windows from the saved weights took 0.6 s (under 2 ms a window).
  The saved model is 12 MB (`models/bag-gain4-noamp/`, three LightGBM text files and `config.json`).
- Reproducibility: `predict` from the saved weights reproduces the submitted file exactly (checked).
- No GPU needed.

## 7. Third-party components and licences

| Component | Licence |
|---|---|
| numpy, pandas, scipy, scikit-learn | BSD-3-Clause |
| LightGBM | MIT |
| pyarrow | Apache-2.0 |
| python-calamine | MIT |
| PyTorch (only for the unused CNN experiments) | BSD-3-Clause |

Our code: MIT. No external datasets or pretrained models.

## 8. Live-operation notes (rules section 9)

- No future samples, whole-recording statistics or batch processing: each window is processed alone.
- The model needs the 8 EMG and 6 IMU channels of one 1.4 s window; it tolerates 165-250 rows/s
  (the training range) but assumes the channel order of the Aura band.

## 9. Earlier second pick: `bag-bands-gain4` (final pick until 2026-11-30)

Public LB 0.588, CV 0.646. Identical to `bag-gain4-noamp` in every respect except that it also uses the
EMG amplitude group: log RMS, log MAV, log waveform length and the log level of the low band per channel,
plus the mean and maximum log RMS (34 values).

- Train: `python -m aura train --model bag-bands-gain4` (writes `models/bag-bands-gain4/`).
- Predict: `python -m aura predict --model-dir models/bag-bands-gain4`.
- Measured 2026-11-27 on the same machine: training 143 s, prediction of the 348 test windows 0.4 s;
  model 12 MB. `predict` from the saved weights reproduces the submitted file exactly (checked).
