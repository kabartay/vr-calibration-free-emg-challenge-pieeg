# Design log

The experiment log: every decision and measured number, failures included. Rules and data facts live in
[COMPETITION.md](COMPETITION.md) and [DATA.md](DATA.md); code layout in [ARCHITECTURE.md](ARCHITECTURE.md);
planned and finished work in `openspec/changes/`.

## 1. Problem

Classify 1.4 s windows of 8-channel EMG + 6-axis IMU into six gestures, for people absent from the 28
training sessions. Macro F1 over 348 test actions in 5 files. The test mix is very likely 50% rest and
10% per gesture (DATA.md), so the five gesture classes carry five sixths of the score. The organisers
will check the top models live on the device with new users, which favours a calibration-free model.

## 2. Plan

| Step | OpenSpec change | Status |
|---|---|---|
| Layered codebase, windows, folds, metric, LightGBM + CNN baselines, first submission | `establish-baseline-pipeline` | in progress |
| Cross-person model: crop positions, feature groups, CNN tuning, seeds, blend | `improve-cross-person-model` | not yet proposed |
| Transductive arms (per-file balancing / normalisation): owner decides | part of the above | measured, not adopted |

## 3. Decisions

| Date | Decision | Why | Evidence |
|---|---|---|---|
| 2026-11-24 | Excel converted once to parquet | 2.5 s per Excel file, 0.05 s per parquet | `python -m aura convert` |
| 2026-11-24 | Validation group = session; 7 folds of 4 sessions, seed 20261124 | No participant column; session is the finest grouping that cannot leak a segment | `aura/domain/folds.py` |
| 2026-11-24 | Only segments of at least 1.2 s become windows | They number exactly 60 per session, like the test files; short rests (0.75 s) never reach the test | DATA.md |
| 2026-11-24 | Evaluate on centre-cut windows (position 0.5) | The test windows' within-window time profile matches centre cuts: mean KS 0.080 at 0.5 vs 0.218 at the start and 0.177 at the end; the gyro profile matches to the third decimal | `scripts/experiments/crop_position.py`, section 5.1 |
| 2026-11-24 | torch and LightGBM never in one process | Segfault on import of both (OpenMP runtimes) | presets import adapters lazily; `tests/test_architecture.py` |
| 2026-11-24 | Adoption: paired bootstrap over sessions, CI > 0 and at most 7 of 28 sessions losing | 6 windows per gesture per session make session scores noisy; requiring every session to gain would reject everything | `aura/domain/metric.py` |
| 2026-11-24 | Default decision is the per-window arg-max; per-file balancing is a separate, named arm | Balancing uses the whole test file (rules section 9: must be disclosed; impossible live). Owner decides before any submission uses it | `aura/domain/decision.py` |

## 4. Results

All MEASURED with `python -m aura cv` (7 session-disjoint folds, 1,679 evaluation windows, one per
segment). "Balanced" = the same probabilities with the per-session balanced decision (T = 0.3).

| Run | Model | Train crops | Eval crop | Macro F1 | Balanced | Folds (min-max) | Notes |
|---|---|---|---|---|---|---|---|
| `lgbm-eval0` | LightGBM, all features | 0, 0.5, 1 | 0.0 | 0.6145 | 0.713 (T=1) | 0.47-0.80 | evaluation at the segment start: easier than the test (onset visible) |
| `lgbm` | LightGBM, all features | 0, 0.5, 1 | 0.5 | 0.5465 | 0.618 | 0.36-0.77 | first honest baseline; pinch F1 0.18 |
| `cnn-quick` | CNN | 0, 0.5, 1 | 0.0 | 0.326 (fold 0 only) | | | LightGBM on the same fold: 0.58 |

## 5. Findings

### 5.1 The test windows are centre cuts (2026-11-24)

Profile features (activity per quarter of the window relative to the window mean, for EMG and the gyro
norm) are independent of a person's amplitude. Their distributions over the test actions were compared
with training crops at positions 0-1 (fraction of the segment's slack):

| Position | 0.0 | 0.25 | 0.4 | 0.45 | **0.5** | 0.55 | 0.6 | 0.75 | 1.0 |
|---|---|---|---|---|---|---|---|---|---|
| Mean KS | 0.218 | 0.144 | 0.113 | 0.091 | **0.080** | 0.093 | 0.105 | 0.126 | 0.177 |

The gyro first/last-quarter profile is 0.213 / -0.193 in the test and 0.213 / -0.194 at position 0.5.

### 5.2 Per-file balancing is worth about +0.07 (2026-11-24)

Each test file very likely follows the protocol mix (30 rest, 6 per gesture per session). Balancing the
probabilities of one session to that mix before the arg-max (Sinkhorn on `p^(1/T)`) gives on `lgbm`:
T = 1: 0.611, 0.5: 0.617, 0.3: 0.618, 0.2: 0.618, 0.1: 0.604, 0.05: 0.576 (argmax 0.5465). The paired
bootstrap at T = 1: +0.065, 95% CI [+0.031, +0.094], 5 of 28 sessions losing. Test file 3 holds about
two sessions; the shares still hold for the file. Not adopted: it needs the owner's yes (section 3).

### 5.3 Weak sessions

On `lgbm`, sessions 22, 13, 11, 16 and 5 score 0.14-0.18 macro F1 while the best exceed 0.8. Sessions
11 and 22 are in the 45 Hz IMU group (DATA.md); test file 3 has that IMU rate too.

## 6. Ideas not yet tried

- Feature ablation: amplitude-free EMG only, EMG only, IMU only (presets exist).
- Per-window channel normalisation in the CNN, more crops, smaller network, seed averaging.
- Blend LightGBM + CNN.
- Riemannian (covariance tangent-space) features of the high-passed EMG, a standard cross-subject EMG/EEG tool.
- Label smoothing over the onset: the first part of a gesture segment may still be the transition.
