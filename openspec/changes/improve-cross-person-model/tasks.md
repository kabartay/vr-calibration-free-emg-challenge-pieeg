## 1. Training crops

- [x] 1.1 Centre-heavy crops 0.3-0.7 vs 0/0.5/1: 0.5876 vs 0.5465 (MEASURED, `lgbm-c5`). Verify: `python -m aura compare --base lgbm --new lgbm-c5`
- [x] 1.2 Wide crops 0.5618, centre only 0.5443, both below c5 (MEASURED). Verify: `compare --base lgbm-c5 --new lgbm-w5`

## 2. Features

- [x] 2.1 Ablations: noamp 0.5865, EMG only 0.4884, IMU only 0.4756 (MEASURED). Verify: `python -m aura cv --model lgbm-noamp` etc.
- [x] 2.2 Covariance group `lgbm-cov` 0.6169, +0.029 CI [-0.007, +0.060]; balanced +0.038 CI [+0.013, +0.065]; low band (`lgbm-cov2`) 0.6046 (MEASURED). Verify: `compare --base lgbm-c5 --new lgbm-cov`

## 3. CNN

- [x] 3.1 CNN with 7 centre-region crops: 0.4823 (MEASURED, `cnn-c7`). Verify: `python -m aura cv --model cnn --train-positions 0.2,...,0.8 --run cnn-c7`
- [x] 3.2 Channel rotation 0.4904 (`cnn-shift1-c7`); LightGBM seed 1 0.6192 vs 0.6169: seed noise ~0.003 (MEASURED). Verify: `python -m aura cv --model cnn-shift1 ...`

## 4. Blend and submission

- [x] 4.1 Blend `lgbm-cov` + `cnn-c7` 3:1: 0.6231 (+0.006), not kept (MEASURED). Verify: `python -m aura blend --runs lgbm-cov,cnn-c7 --weights 3,1`
- [x] 4.2 Transductive arms: balanced +0.10 (LB 0.716), `lgbm-groupz` no gain. Owner 2026-11-25: final picks = one arg-max, one balanced. Verify: DESIGN 3, 5.6
- [x] 4.3 Submission files written and submitted 2026-11-25: arg-max LB 0.563, balanced LB 0.716 (MEASURED). Verify: `kaggle competitions submissions`

## 5. Docs

- [x] 5.1 docs/DESIGN.md results table and findings; README status

## 6. Code quality (owner request 2026-11-25)

- [x] 6.1 Typed error hierarchy (`aura/domain/errors.py`), no `assert` in library code, CLI exit status 2 on reported errors. Verify: `pytest tests/domain/test_errors.py tests/adapters/test_run_store_and_cli.py` (passed)
- [x] 6.2 Validated `Window`/`WindowSet`, weak-key `FeatureCache`, `OutOfFold` record, command classes, abstract `Preset`. Verify: fold 0 of `lgbm-cov` reproduces 0.5368 after the refactor (MEASURED)

## 7. Leaderboard gap

- [x] 7.1 Per-session self-training: -0.04 to -0.07 vs balancing (MEASURED, `scripts/experiments/self_training.py`); rejected
- [x] 7.2 Gap analysis: within-session ceiling 0.692; test_3 holds training session 23 verbatim (60 actions) — a leak, not used (MEASURED, DESIGN 5.8)
- [x] 7.3 Overlap already reported by another participant (2026-11-03) and excluded from scoring by the host (2026-11-04); session 23 stays ordinary training data (DESIGN 5.9)

## 8. Ideas from public notebooks (2026-11-25)

- [x] 8.1 Notebook review recorded (DESIGN 5.10)
- [x] 8.2 Sub-band + half-window covariances: 3-seed mean 0.6346 vs 0.6164, +0.018 CI [-0.011, +0.045] (MEASURED, `lgbm-bands-x3`)
- [x] 8.3 Mains-free spectra 0.6088, eigen shares 0.6146, ExtraTrees 0.5484, logistic 0.4968, blends no gain (MEASURED); rejected
- [x] 8.4 Submitted 2026-11-25 (owner): public LB 0.542 vs 0.563 for `lgbm-cov` (MEASURED); within public-split noise

## 9. Per-window robustness (2026-11-25)

- [x] 9.1 Booster bagging inside the model (`n_seeds`): `bag-bands` 0.6346 = mean of 3 seed runs (MEASURED)
- [x] 9.2 Gain augmentation: 2 copies 0.6449, 4 copies 0.6461 (+0.030 vs `lgbm-cov-x3`, CI [+0.0004, +0.058]), adopted (MEASURED)
- [x] 9.3 Regularised trees 0.6316, 7 crops 0.6436, gain + 7 crops 0.6390, CNN v2 0.5034 (MEASURED)
- [x] 9.4 Submitted 2026-11-25 (owner): public LB 0.588, best legitimate score (MEASURED)

## 10. Further per-window ideas (2026-11-25)

- [x] 10.1 Channel-rotation copies: 0.6303 (-0.016), rejected (MEASURED, `bag-gain4-rot`)
- [x] 10.2 Activity-shape features for pinch: 0.6416 (-0.005), rejected (MEASURED, `bag-gain4-shape`)
- [x] 10.3 Bigger bag (5 boosters, 6 gain copies): 0.6447 (-0.001), no gain (MEASURED, `bag5-gain6`)
- [x] 10.4 Gain copies without the EMG amplitude group: CV 0.6509, public LB 0.610; adopted and submitted (MEASURED, `bag-gain4-noamp`). 800 rounds 0.6429, rejected

## 11. Last ablations (2026-11-25)

- [x] 11.1 noamp without time profile 0.6489, noamp + 7 crops 0.6424, 6 gain copies 0.6468: none beat 0.6509 (MEASURED)
- [x] 11.2 Covariance recentring per recording 0.6552 (+0.004, CI [-0.020, +0.027], 17/28 lose): not adopted; per-file and not live-capable (MEASURED, DESIGN 5.12)
- [x] 11.3 Saved-model path (`train`, `predict`, `GesturePredictor`) and SOLUTION.md draft
- [x] 11.4 Auxiliary hand-tracking targets: 0.6400 (-0.011), rejected; blends of the noamp family at most +0.0015 (MEASURED, DESIGN 5.13)
- [x] 11.5 Per-window rate correction 0.6405 and larger trees 0.6456: both below 0.6509, rejected (MEASURED)
- [x] 11.6 Session-robust feature selection: 20% drop CV 0.6600 but public LB 0.544 (vs 0.610); 40% drop 0.6446; not adopted (MEASURED, DESIGN 5.14)
