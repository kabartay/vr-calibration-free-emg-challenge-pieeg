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
| Layered codebase, windows, folds, metric, LightGBM + CNN baselines, first submission | `establish-baseline-pipeline` | done 2026-11-24 |
| Cross-person model: crop positions, feature groups, CNN tuning, seeds, blend | `improve-cross-person-model` | in progress |
| Transductive arms (per-file balancing / normalisation): owner decides | part of the above | measured, not adopted |

## 3. Decisions

| Date | Decision | Why | Evidence |
|---|---|---|---|
| 2026-11-24 | Excel converted once to parquet | 2.5 s per Excel file, 0.05 s per parquet | `python -m aura convert` |
| 2026-11-24 | Validation group = session; 7 folds of 4 sessions, seed 20261124 | No participant column; session is the finest grouping that cannot leak a segment | `aura/domain/folds.py` |
| 2026-11-24 | Only segments of at least 1.2 s become windows | They number exactly 60 per session, like the test files; short rests (0.75 s) never reach the test | DATA.md |
| 2026-11-24 | Evaluate on centre-cut windows (position 0.5) | The test windows' within-window time profile matches centre cuts: mean KS 0.080 at 0.5 vs 0.218 at the start and 0.177 at the end; the gyro profile matches to the third decimal | `scripts/experiments/crop_position.py`, section 5.1 |
| 2026-11-24 | torch and LightGBM never in one process | Segfault on import of both (OpenMP runtimes) | presets import adapters lazily; `tests/test_architecture.py` |
| 2026-11-24 | Adoption: paired bootstrap over sessions, CI > 0 and more sessions gaining than losing | 6 windows per gesture per session: one flipped window moves a session's macro F1 by ~0.05. The first rule (at most 7 of 28 losing) rejected `lgbm-c5` despite CI [+0.011, +0.072]; relaxed the same day | `aura/domain/metric.py` |
| 2026-11-24 | Training crops at 0.3, 0.4, 0.5, 0.6, 0.7 by default | Measured best of four crop plans; matches the centre-cut test | results `lgbm-c5` |
| 2026-11-25 | ~~Final picks: one arg-max file and one balanced file~~ **withdrawn the same day** | The host FAQ (2026-11-13) forbids rebalancing to the protocol's class counts; the balanced file may not be a final pick | DESIGN 5.9 |
| 2026-11-25 | `bag-gain4-noamp` replaces `bag-bands-gain4` | CV 0.6509 vs 0.6461 and public 0.610 vs 0.588; no amplitude features is also the safer design for new wearers | DESIGN 5.11 |
| 2026-11-25 | `bag-bands-gain4` is the main model | +0.030 vs the seed-averaged `lgbm-cov`, CI above zero, 7/28 sessions lose | DESIGN 5.11 |
| 2026-11-25 | Submissions use the arg-max decision only; the CLI refuses `balanced` for submission files | Host FAQ: no class counts, proportions, rebalancing or priors | `SUBMIT_DECISIONS` in `aura/domain/decision.py` |
| 2026-11-25 | The test_3 / session 23 overlap is never used | Rules section 6 (no hidden labels, report leakage privately) | DESIGN 5.8 |
| 2026-11-24 | Per-session feature standardisation dropped | No gain (0.5803 vs 0.5876) and would need disclosure | `lgbm-groupz` |
| 2026-11-24 | Default decision is the per-window arg-max; per-file balancing is a separate, named arm | Balancing uses the whole test file (rules section 9: must be disclosed; impossible live). Owner decides before any submission uses it | `aura/domain/decision.py` |

## 4. Results

All MEASURED with `python -m aura cv` (7 session-disjoint folds, 1,679 evaluation windows, one per
segment). "Balanced" = the same probabilities with the per-session balanced decision (T = 0.3).

| Run | Model | Train crops | Eval crop | Macro F1 | Balanced | Folds (min-max) | Notes |
|---|---|---|---|---|---|---|---|
| `lgbm-eval0` | LightGBM, all features | 0, 0.5, 1 | 0.0 | 0.6145 | 0.713 (T=1) | 0.47-0.80 | evaluation at the segment start: easier than the test (onset visible) |
| `lgbm` | LightGBM, all features | 0, 0.5, 1 | 0.5 | 0.5465 | 0.618 | 0.36-0.77 | first honest baseline; pinch F1 0.18 |
| `cnn-quick` | CNN | 0, 0.5, 1 | 0.0 | 0.326 (fold 0 only) | | | LightGBM on the same fold: 0.58 |
| `lgbm-c5` | LightGBM, all features | 0.3-0.7 x5 | 0.5 | 0.5876 | 0.679 | | **adopted** over `lgbm`: +0.041, CI [+0.011, +0.072], 10/28 sessions lose |
| `lgbm-w5` | LightGBM, all features | 0-1 x5 | 0.5 | 0.5618 | 0.637 | | vs c5: -0.026, CI [-0.052, +0.000] |
| `lgbm-c1` | LightGBM, all features | 0.5 | 0.5 | 0.5443 | 0.635 | | one crop per segment is too little data |
| `lgbm-noamp` | no EMG amplitude group | c5 | 0.5 | 0.5865 | 0.660 | | amplitude neutral for arg-max, helps balanced |
| `lgbm-emg` | EMG groups only | c5 | 0.5 | 0.4884 | 0.603 | | IMU adds ~0.10 |
| `lgbm-imu` | IMU only | c5 | 0.5 | 0.4756 | 0.502 | | |
| `lgbm-groupz` | all + per-session z-score | c5 | 0.5 | 0.5803 | 0.623 | | transductive normalisation: no gain, dropped |
| `lgbm-cov` | all + log-covariance | c5 | 0.5 | 0.6169 | 0.717 | | vs c5: +0.029, CI [-0.007, +0.060] (arg-max); balanced +0.038, CI [+0.013, +0.065], 6/28 lose; **current best**, pinch F1 0.18 -> 0.35 |
| `lgbm-cov2` | all + log-covariance high and low band | c5 | 0.5 | 0.6046 | 0.715 | | low band adds nothing |
| `lgbm-cov-s1` | as `lgbm-cov`, seed 1 | c5 | 0.5 | 0.6192 | 0.722 | | seed noise about 0.003 |
| `lgbm-bands` | lgbm-cov + sub-band (10-30, 30-45, 70-112 Hz) and half-window covariances | c5 | 0.5 | 0.6267 | | | vs `lgbm-cov` +0.010, CI [-0.017, +0.036]; seeds 1, 2: 0.6095, 0.6324 |
| `lgbm-cov` seeds 1, 2 | as `lgbm-cov` | c5 | 0.5 | 0.6192, 0.6321 | | | seed spread about ±0.01 |
| `lgbm-bands-x3` | mean of `lgbm-bands` seeds 0-2 | c5 | 0.5 | **0.6346** | 0.719 | | vs `lgbm-cov-x3` (0.6164): +0.018, CI [-0.011, +0.045]; **candidate** |
| `cov-bands-x6` | mean of both, 3 seeds each | c5 | 0.5 | 0.6353 | 0.724 | | vs single `lgbm-cov`: +0.019, CI [-0.001, +0.039] |
| `bag-bands` | lgbm-bands, 3 boosters averaged inside the model | c5 | 0.5 | 0.6346 | | | equals the mean of 3 separate seed runs; reference for 5.11 |
| `bag-bands-reg` | bag-bands, 7 leaves, lr 0.02, 900 rounds, feature fraction 0.3, L2 5 | c5 | 0.5 | 0.6316 | | | no gain |
| `bag-bands-c7` | bag-bands | 0.2-0.8 x7 | 0.5 | 0.6436 | | | +0.009 vs c5 |
| `bag-bands-gain` | bag-bands + 2 per-channel EMG gain copies (log-gain sd 0.3) | c5 | 0.5 | 0.6449 | | | +0.010 vs bag-bands |
| `bag-bands-gain05` | as above, log-gain sd 0.5 | c5 | 0.5 | 0.6426 | | | jitter strength not sensitive |
| **`bag-bands-gain4`** | bag-bands + 4 gain copies (sd 0.3) | c5 | 0.5 | **0.6461** | | | **adopted**: vs `lgbm-cov-x3` +0.030, CI [+0.0004, +0.058], 7/28 lose |
| `bag-gain4-rot` | bag-bands-gain4 + EMG channels rotated by -1 and +1 | c5 | 0.5 | 0.6303 | | | -0.016: rejected; the band sits consistently |
| `bag-gain4-shape` | bag-bands-gain4 + activity-shape features (|x|/RMS percentiles, envelope attack/decay, quarter ZC) | c5 | 0.5 | 0.6416 | | | -0.005, CI [-0.016, +0.007]; pinch 0.37 -> 0.33; rejected |
| **`bag-gain4-noamp`** | bag-bands-gain4 without the EMG amplitude group | c5 | 0.5 | **0.6509** | | | +0.005 vs gain4, CI [-0.010, +0.020]; **current model** (gain copies already scramble amplitude) |
| `bag-gain4-noamp-notime` | noamp without the time-profile group | c5 | 0.5 | 0.6489 | | | -0.002: keep the group |
| `bag-gain4-noamp-c7` | noamp | c7 | 0.5 | 0.6424 | | | -0.009: extra crops do not stack with gain copies |
| `bag-gain6-noamp` | noamp, 6 gain copies | c5 | 0.5 | 0.6468 | | | -0.004, CI [-0.014, +0.006] |
| `bag-gain4-noamp-rc` | noamp, covariances recentred per recording (per-file, not live-capable) | c5 | 0.5 | 0.6552 | | | +0.004, CI [-0.020, +0.027], 17/28 sessions lose; pinch 0.37 -> 0.30; not adopted (DESIGN 5.12) |
| `bag-gain4-noamp-aux` | noamp + 8 predicted hand-tracking values (curls, pinch, openness, thumb-up; out-of-session regressors) | c5 | 0.5 | 0.6400 | | | -0.011, CI [-0.026, +0.003]; pinch unchanged; rejected (DESIGN 5.13) |
| `bag-gain4-noamp-rate` | noamp, frequency features at each window's own rate (150-300 rows/s) | c5 | 0.5 | 0.6405 | | | -0.010, CI [-0.021, +0.000]: the nominal rate is better; rejected |
| `bag-gain4-noamp-big` | noamp, 31 leaves, min 10 per leaf, feature fraction 0.7 | c5 | 0.5 | 0.6456 | | | -0.005: capacity is not the limit |
| `bag-gain4-noamp-tta4` | noamp, probabilities averaged over the window and 4 per-channel gain copies of it (test-time, per window) | c5 | 0.5 | 0.6437 | | | -0.007, CI [-0.016, +0.001], 12/28 sessions losing; pinch 0.377 -> 0.364; rejected |
| `bag-gain4-noamp-fine` | noamp + log-covariances in 10-20, 20-30, 70-90, 90-112 Hz (finer filter bank) | c5 | 0.5 | 0.6499 | | | -0.001, CI [-0.014, +0.012], 13/28 losing; pinch 0.377 -> 0.359; rejected |
| `bag-gain4-noamp-joint` | noamp + log-map of the 14x14 correlation of EMG envelopes and IMU axes | c5 | 0.5 | 0.6437 | | | -0.007, CI [-0.025, +0.009], 16/28 losing; open +0.03, point -0.05; rejected |
| `hgb-gain4-noamp` | scikit-learn HistGradientBoosting (400 iterations, 15 leaves, feature fraction 0.5) on the noamp features and 4 gain copies | c5 | 0.5 | 0.6400 | | | -0.011 alone; pinch 0.30; 45 min of CV on a busy machine |
| `blend-noamp-hgb31` | 3:1 blend of `bag-gain4-noamp` and `hgb-gain4-noamp` (1:1 0.6471, 2:1 0.6531) | c5 | 0.5 | 0.6547 | | | +0.004, CI [-0.004, +0.011], 6/28 losing; weight chosen on the same OOF; not adopted |
| `bag-gain4-noamp-ds2` | noamp minus the 20% most session-dependent columns (eta² session − eta² gesture, fitted in training) | c5 | 0.5 | 0.6600 | | | +0.009, CI [-0.008, +0.026]; **public LB 0.544 vs 0.610**: not adopted |
| `bag-gain4-noamp-ds4` | as above, 40% dropped | c5 | 0.5 | 0.6446 | | | -0.006 |
| blends of the noamp family | noamp + gain4 / + gain6 + notime / + aux | c5 | 0.5 | 0.6373-0.6524 | | | at most +0.0015: noise |
| `bag-gain4-r800` | bag-bands-gain4, 800 rounds | c5 | 0.5 | 0.6429 | | | -0.003: no gain |
| `bag5-gain6` | bag-bands-gain4 with 5 boosters and 6 gain copies | c5 | 0.5 | 0.6447 | | | -0.001, CI [-0.010, +0.006]: saturated |
| `bag-bands-gain-c7` | gain + 7 crops | c7 | 0.5 | 0.6390 | | | does not stack |
| `cnn-v2-c7` | CNN + notebook augmentation set (time warp, channel dropout, noise, gain 0.35, shift 1) + subject-adversarial head, 60 epochs | c7 | 0.5 | 0.5034 | | | +0.013 over `cnn-shift1-c7`; 3:1 blend with `bag-bands-c7` 0.6509 |
| `lgbm-nomains` | lgbm-cov, 45-70 Hz left out of spectra | c5 | 0.5 | 0.6088 | | | no gain in CV |
| `lgbm-eigen` | lgbm-cov + covariance eigenvalue shares | c5 | 0.5 | 0.6146 | | | no gain |
| `lgbm-full` | bands + eigen + mains-free | c5 | 0.5 | 0.6269 | | | same as bands |
| `et-cov` | ExtraTrees, lgbm-cov features | c5 | 0.5 | 0.5484 | | | blend with lgbm-cov 0.6071 (1:1), 0.6134 (2:1): no gain |
| `lr-cov` | logistic regression, lgbm-cov features | c5 | 0.5 | 0.4968 | | | blend 0.6048: no gain |
| `cnn-shift1-c7` | CNN + channel rotation | 0.2-0.8 x7 | 0.5 | 0.4904 | 0.520 | | +0.008 over `cnn-c7`; still far below LightGBM |
| `cnn-c7` | CNN | 0.2-0.8 x7 | 0.5 | 0.4823 | 0.515 | | blend with `lgbm-cov` 3:1: 0.6231 (+0.006), not kept |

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

### 5.4 What carries the signal (2026-11-24)

EMG alone 0.488, IMU alone 0.476, both 0.588: the two streams are complementary and of similar
strength across people. Dropping the EMG amplitude group changes nothing with the arg-max (0.5865), so
the model already leans on amplitude-free cues. The trace-normalised covariance (log-Euclidean tangent
space) adds the most of any group (+0.029), mainly on pinch and thumb-up.

### 5.5 First submission files (2026-11-24)

`lgbm-cov` fitted on all 28 sessions. Arg-max predicts 211 rest of 348 (61%; the protocol implies
~50%) and 54 point; the balanced decision gives 180 rest and 30-36 per gesture. The two files agree on
85% of actions. Both submitted on 2026-11-25 (owner's go).

### 5.6 Leaderboard agrees with CV; the top is elsewhere (2026-11-25)

| Submission | CV | Public LB |
|---|---|---|
| `lgbm-cov.csv` (arg-max, calibration-free) | 0.617 | 0.563 |
| `lgbm-cov-bal-balanced.csv` (per-file balanced) | 0.717 | 0.716 |

The session-disjoint CV predicts the leaderboard, so the test people are new people as claimed. The
public leaderboard on 2026-11-25 (367 teams): 1st 1.000 (two teams), 10th 0.925, 50th 0.854, 100th
0.821, median 0.697. Our balanced file would rank about 175th. The order of actions inside a test file
shows no protocol pattern (checked on our predictions), so the top is not an ordering leak we can see.
The likely lever is unsupervised adaptation to each test file: within one person the gestures
separate far more easily than across people, and a test file is one or two people's whole session.

Seed check: `lgbm-cov` with seed 1 scores 0.6192 (balanced 0.7218) vs 0.6169 (0.7172) at seed 0.

### 5.7 Per-session self-training fails (2026-11-25)

`scripts/experiments/self_training.py`: inside each held-out session, standardise the features, take
the balanced predictions of `lgbm-cov` as pseudo-labels, fit a cross-fitted logistic regression on the
session alone and mix its probabilities with the cross-person model's, for 1-5 rounds. Every setting
lost to plain balancing (0.7172): -0.039 to -0.074, all 95% intervals below zero, 18-22 of 28 sessions
losing. The arg-max score rose slightly (to 0.643), but the balanced one fell: the pseudo-labels'
errors are self-confirming. Not pursued in this form.

### 5.8 Within one person the ceiling is low; test_3 contains training session 23 (2026-11-25)

`scripts/experiments/within_session.py`: logistic regression trained and tested inside each session
(leave one segment out, features standardised within the session) reaches only 0.692 macro F1 (median
session 0.695, worst 0.301). A per-person model on 59 windows is no better than our cross-person model
with balancing (0.717). Window metadata (rows, duration, rows per second) does not differ by class.

Search for test windows inside the training sessions (consecutive-sample differences survive the
mean-centring): **60 of the 110 actions of test_3 are identical to stretches of training session 23**;
no matches in test_1, 2, 4, 5. So test_3 is session 23 plus about 50 actions of another person.

Rules section 6 forbids obtaining or using hidden test labels and asks that suspected leakage be
reported privately to the host. We do not use the match: no label lookup, no matching code in the
pipeline. The submissions come from models trained on all 28 sessions as the rules intend. The owner
decides whether to report it (recommended) and whether to drop session 23 from training.

### 5.9 Host rulings change the target (2026-11-25)

The competition discussion (host posts of 2026-10-29, 11-04, 11-13; COMPETITION.md) settles three things:

1. The test_3 overlap was reported by another participant on 2026-11-03 and the 60 actions are excluded
   from scoring. Nothing to report; never use the overlap.
2. **Rebalancing to the protocol's class counts is forbidden.** Our `balanced` file (LB 0.716) is out;
   only arg-max submissions count. Our legitimate public score is 0.563 (CV 0.617).
3. The live check classifies each window independently, without calibration. Per-file normalisation is
   allowed with disclosure but would not hold live. The leaderboard top (0.95-1.00) relies on v1 and the
   overlap; the host says such entries will be disqualified.

So the target is the calibration-free arg-max model, measured by `cv_macro_f1`. Public notebooks were read
for ideas the same day (section 5.10).

### 5.10 Public notebooks (read as text, 2026-11-25)

Fifteen notebooks pulled with `kaggle kernels pull` into `refs/notebooks/` (not in git), converted to text
and read; none executed. Saved outputs were absent, so only scores typed into markdown are known.

| Notebook | Claimed score | Method in one line | Usable for us |
|---|---|---|---|
| foysalemonshanto, 4 data leaks | LB 1.000 (v1) | duration, protocol order, yaw clock, test_3 = train_23 | nothing; v1-era, the reason for v2 |
| arsen123, hum removal | CV 0.74, LB 0.827 | CSP + multi-band and half/third-window covariances, RBF kernel ridge, heavy per-file adaptation | the covariance/CSP features; not the adaptation |
| avikdas567, multimodal | CV 0.651 (LGBM), 0.672 (LGBM+XGB+CatBoost) | 165 features, GBM ensemble, OOF class multipliers | the ensemble (+0.021) |
| shawnjuyangke v1 / v4 | LB 0.578 / 0.662 | Conv-Transformer + STFT branch, SupCon, subject-adversarial head; v4 adds BN re-estimation and Tent on test | v1 recipe (augmentation, SupCon); not Tent |
| subhanjan33, EDA | qualitative | leave-one-person-out logistic regression; mains hum at 50 Hz in most files, 60 Hz in 7 train and 2 test files | exclude 45-70 Hz from spectral features |
| rishabhbafna (2), mathieuw, swarnasekhardhar, chaitanyajamble | none quoted | sub-band tangent covariances, ring-DFT features; all use forbidden quotas, priors, the overlap or duration | individual features only |
| sanjay0614 | blends LB 0.53-0.65 | 557 features incl. sorted-channel vectors, envelope shape | sorted / relative channel features |

Arms built from them (presets `lgbm-bands`, `lgbm-nomains`, `lgbm-eigen`, `lgbm-full`, `et-cov`,
`lr-cov`): sub-band covariances skipping the mains range (10-30, 30-45, 70-112 Hz) plus first/second
half covariances; spectral shares without 45-70 Hz; covariance eigenvalue shares; ExtraTrees and
logistic regression for an ensemble. Not taken: test-time adaptation (Tent, BN re-estimation,
pseudo-labels, per-file z-scoring; they fail the live check), class multipliers fitted to the
protocol mix (a prior), bands above 100 Hz (our rate is ~225 rows/s).

Outcome: only the sub-band and half-window covariances help, +0.010 for one seed and +0.018 averaged over
three; the interval still touches zero, so the gain is likely but not proven. Mains-free spectra,
eigenvalue shares and model diversity (ExtraTrees, logistic regression) did not help. Seed noise of a
single LightGBM run is about ±0.01, so single-seed comparisons below 0.02 are not decisive; compare
seed-averaged runs from now on.

### 5.11 Per-window robustness: bagging and gain augmentation (2026-11-25)

Each LightGBM preset can average several boosters (`n_seeds`), which makes one CV run as steady as
three separate seeds (`bag-bands` 0.6346 = mean of three runs). On that base:

- Per-channel gain augmentation (copies of each training window with every EMG channel scaled by
  exp(N(0, 0.3)), simulating electrode contact of a new wearer) is the one lever that helps:
  2 copies 0.6449, 4 copies 0.6461. Adopted (`bag-bands-gain4`), the first arm to pass the adoption rule
  against the earlier best.
- More crops (0.2-0.8) help on their own (+0.009) but not on top of gain augmentation.
- Stronger tree regularisation does not help.
- The CNN with the public notebooks' augmentation and a subject-adversarial head rises only to 0.503;
  the recipe does not close the gap to LightGBM here.
- Later the same day: channel-rotation copies (0.630), activity-shape features for pinch (0.642) and a
  bigger bag with more copies (0.645) all failed to beat `bag-bands-gain4` (0.646). The model looks
  saturated on these 28 sessions; pinch (F1 ~0.37) remains the weak class. Dropping the EMG amplitude
  group on top of the gain copies gave 0.6509 (CV) and 0.610 (public LB): the copies make absolute
  amplitude unreliable, and the model is better without it. It became the current model (owner's
  standing instruction: submit what beats `bag-bands-gain4`).

### 5.12 Recording-level recentring does not pay (2026-11-25)

arsen123's notebook (CV 0.74, LB 0.827) relies on per-file gain scaling, covariance recentring, rank
normalisation and neighbour smoothing, with no ablation without them. We measured the main one,
Riemannian recentring of every covariance on its recording's log-Euclidean mean (`aura/domain/alignment.py`):
0.6552 vs 0.6509, +0.004 with a 95% interval of [-0.020, +0.027] and 17 of 28 sessions losing. Combined
with the need to disclose it and its failure in the single-window live check, it is not adopted. Our
earlier per-file feature z-scoring (`lgbm-groupz`) also gave nothing, so per-file normalisation is not
where the notebook's margin comes from for our features.

### 5.13 Hand-tracking values as auxiliary targets do not help (2026-11-26)

The training files carry camera hand-tracking values on every guided row (`thumb_curl` ... `pinky_curl`,
`pinch`, `openness`, `thumb_up`). They are forbidden as inputs, but they may be training targets. The
`pinch` score separates pinch from everything else (mean 0.53 vs at most 0.21), so we regressed all eight
from the window features (LightGBM, predictions for training rows from regressors that never saw the
session) and gave the predictions to the classifier. Result 0.6400 vs 0.6509: predicting the hand pose
from another person's EMG is as hard as predicting the gesture, so the predictions add nothing new.

With this, the idea list of section 6 and of the public notebooks is exhausted for single-window models:
every variant since `bag-gain4-noamp` lands within ±0.01 of it, the size of seed noise. Two last arms
confirm it: per-window sampling-rate correction of the frequency features (0.6405; the per-window rate
estimate from bursty time stamps may be too noisy) and larger trees (0.6456).

### 5.14 Session-robust feature selection: CV up, leaderboard down (2026-11-26)

Dropping the columns whose variance is explained more by the session than by the gesture (fitted on the
training folds only) gave the best CV yet at 20% (0.6600, +0.009, interval covering zero) and 0.6446 at
40%. The 20% model scored 0.544 on the public leaderboard, 0.066 below `bag-gain4-noamp`, while the two
files differ on 9% of actions. The selection is fitted to what separates the 28 training sessions, which
need not be what separates the test people; CV cannot see that, because its held-out sessions come from
the same pool. Not adopted; the final picks stay `bag-gain4-noamp` and `bag-bands-gain4`.

### 5.15 The public per-file pipeline (2026-11-30)

Eleven public notebooks new or re-run since 5.10 were pulled and read as text. Every public score near
0.80 (0.805, 0.827 disclosed by other teams) comes from arsen123's Apache-2.0 package
`aura-emg-batch-csp-source`: per-file channel scaling and covariance whitening, multi-band and OVR-CSP
covariance features rank-normalised within each file, RBF kernel ridge with per-file MMD source weights,
and smoothing of each window's probabilities with its two nearest neighbours in the same file. The one
new notebook that classifies each window independently reports 0.498 on held-out recordings, below our
0.651. Per-file statistics are allowed with disclosure (COMPETITION.md) but fail the single-window live
check, which only the prize teams face.

With about five hours left the owner chose a hedge: submit the output of
`ahmednourallah/aura-emg-public-pipeline` (run 2026-11-30, later renamed `0-805-aura-emg-honest-pipeline-why-your-cv-lies` with identical code; public 0.80508, 81% agreement with
`bag-gain4-noamp`) and pick it together with our own `bag-gain4-noamp`, dropping `bag-bands-gain4`. The
file is not our work: it is credited here, in the README and in the submission message, and no code from
it is in this repository. Improving it (their winsorisation clip 4 instead of 8, reported +0.016) needed
about an hour of Kaggle CPU per run without our own validation, so it was not tried.

### 5.16 Final scores (2026-12-01)

Final result 0.671 private, from `public-csp-krr.csv`; our own `bag-gain4-noamp` scored 0.661.

- **CV was the reliable guide.** `bag-gain4-noamp` scored 0.661 private against 0.651 CV; across our six
  own files the private score sits within about 0.06 of CV, as it did for the public score.
- **The public split was close to noise.** Its order of our own files has almost nothing to do with the
  private order. `lgbm-bands-x3` had our worst public score (0.542) and our best private score (0.700),
  above both picks; 5.14's lesson ("CV up, public down: trust public") was the wrong one to draw from a
  288-action split.
- **Per-file adaptation did not carry over.** The public pipeline dropped 0.134 (0.805 to 0.671), and
  the banned protocol rebalancing dropped from 0.716 to 0.656, below the plain arg-max models. What looked
  like a large transductive gain was mostly fitted to the public files. The hedge still paid +0.010 over
  our own pick.
- **What we would do differently:** pick finals by CV and a seed-averaged bag, never by the public score;
  `lgbm-bands-x3` vs `bag-gain4-noamp` was a 0.016 CV difference with an interval through zero, so the
  private winner among them was a coin toss. Averaging several close models (a blend of the band and
  noamp families) would have reduced that variance.

## 6. Ideas not yet tried

- Per-window channel normalisation in the CNN, smaller network, seed averaging (the CNN family stalls at 0.50).
- Label smoothing over the onset: the first part of a gesture segment may still be the transition.

Tried and rejected on 2026-11-27/28: test-time gain averaging, a finer covariance filter bank, the joint
EMG-envelope/IMU correlation, and a second boosting library in a blend (results table; XGBoost and
CatBoost were not installed). With these, about 15 arms have landed within +/-0.01 of
`bag-gain4-noamp`; the feature family is saturated.

## 7. Submissions

Private scores were published at the close (2026-12-01 00:00 UTC).

| Date | File | CV | Public LB | Private LB | Note |
|---|---|---|---|---|---|
| 2026-11-30 | `public-csp-krr.csv` | | 0.805 | **0.671** | public per-file pipeline output, not our work (DESIGN 5.15); **final pick** |
| 2026-11-26 | `bag-gain4-noamp-ds2.csv` | 0.660 | 0.544 | 0.617 | session-robust feature selection; not a final pick |
| 2026-11-25 | `bag-gain4-noamp.csv` | 0.651 | 0.610 | 0.661 | our best CV; **final pick** |
| 2026-11-25 | `bag-bands-gain4.csv` | 0.646 | 0.588 | 0.657 | final pick until 2026-11-30 |
| 2026-11-25 | `lgbm-bands-x3.csv` | 0.635 | 0.542 | **0.700** | band covariances, 3 seeds, single boosters; best private score, not picked |
| 2026-11-25 | `lgbm-cov-bal-balanced.csv` | 0.717 | 0.716 | 0.656 | per-file balanced: **prohibited** by the host FAQ; never a final pick |
| 2026-11-25 | `lgbm-cov.csv` | 0.617 | 0.563 | 0.612 | arg-max, calibration-free |

The public split is small (at most 288 scored actions after the overlap exclusion): a 0.02 swing is a few
windows. See 5.16 for what the private scores say about it.
