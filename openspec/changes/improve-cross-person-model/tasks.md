## 1. Training crops

- [x] 1.1 Centre-heavy crops 0.3-0.7 vs 0/0.5/1: 0.5876 vs 0.5465 (MEASURED, `lgbm-c5`). Verify: `python -m aura compare --base lgbm --new lgbm-c5`
- [x] 1.2 Wide crops 0.5618, centre only 0.5443, both below c5 (MEASURED). Verify: `compare --base lgbm-c5 --new lgbm-w5`

## 2. Features

- [x] 2.1 Ablations: noamp 0.5865, EMG only 0.4884, IMU only 0.4756 (MEASURED). Verify: `python -m aura cv --model lgbm-noamp` etc.
- [x] 2.2 Covariance group `lgbm-cov` 0.6169, +0.029 CI [-0.007, +0.060]; balanced +0.038 CI [+0.013, +0.065]; low band (`lgbm-cov2`) 0.6046 (MEASURED). Verify: `compare --base lgbm-c5 --new lgbm-cov`

## 3. CNN

- [x] 3.1 CNN with 7 centre-region crops: 0.4823 (MEASURED, `cnn-c7`). Verify: `python -m aura cv --model cnn --train-positions 0.2,...,0.8 --run cnn-c7`
- [ ] 3.2 Variants: channel rotation, EMG only, seeds. Verify: `compare`

## 4. Blend and submission

- [ ] 4.1 Blend of the best LightGBM and CNN. Verify: `python -m aura blend --runs ... --out ...`
- [ ] 4.2 Transductive arms measured: balanced decision, `lgbm-groupz`; owner decides. Verify: DESIGN section 5
- [ ] 4.3 Submission files written for the owner's pick. Verify: `submissions/*.csv`, 348 rows

## 5. Docs

- [ ] 5.1 docs/DESIGN.md results table and findings; README status
