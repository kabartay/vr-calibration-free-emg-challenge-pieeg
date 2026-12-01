<!--
Kaggle solution writeup, published 2026-12-01 at
https://www.kaggle.com/competitions/vr-calibration-free-emg-challenge-pieeg/writeups/trust-your-session-disjoint-cv
(Team tab > Create Solution Writeup); DOI 10.34740/KAGGLE/W/129730.
Title (field, 80 max):     Private 0.671: per-window LightGBM; session-disjoint CV beat the public LB
Subtitle (field, 140 max): Calibration-free per-window LightGBM; our pick's CV (0.651) matched private (0.661) while the public LB and per-file adaptation misled
All images 16:9, 1600 x 900 (the editor's crop box is 16:9).
Card image:                docs/figures/writeup_card.png
Media gallery:             pipeline.png, public_vs_private.png, cv_vs_leaderboard.png (same files as inline)
Tags (2-5):                LightGBM, Signal Processing, Feature Engineering, Classification (pick from the editor's list)
Images below load from the public GitHub repo. If the editor does not render external images, upload
docs/figures/pipeline.png, public_vs_private.png and cv_vs_leaderboard.png with its image button and replace the URLs.
Figures: .venv/bin/python scripts/writeup/make_figures.py (byte-identical rebuild).
Links: the GitHub repo. Files: none (weights are derived from the competition data and stay private).
-->

## TL;DR

- **Private 0.671** (final score), from our hedge pick: a public per-file pipeline, disclosed below.
- **Our own model: private 0.661, CV 0.651, public 0.610.** It is a per-window LightGBM with no calibration, no per-file statistics and no test-time adaptation.
- **The lesson:** our 7-fold session-disjoint CV predicted the private board. The public board (at most 288 actions) did not, and neither did per-file adaptation.

Code and a design log with every run, failures included: https://github.com/kabartay/vr-calibration-free-emg-challenge-pieeg

## The problem

The test wearers never appear in training, and no calibration data is given. The model has to handle a new arm, new electrode contact and a new strap position from one 1.4 s window. We treated that as the whole problem: every design choice below either removes wearer-specific information or simulates a new wearer.

## The model

![Pipeline](https://raw.githubusercontent.com/kabartay/vr-calibration-free-emg-challenge-pieeg/main/docs/figures/pipeline.png)

*Each 1.4 s window is classified on its own. Gain augmentation is used in training only.*

- **No absolute amplitude.** EMG level depends on skin, fat and strap tension more than on the gesture, so the EMG features are relative: RMS shares across channels, inter-channel correlations, zero crossings, Hjorth parameters and spectral band shares.
- **Spatial structure.** Log-Euclidean tangent vectors of trace-normalised 8×8 EMG covariances, for the 10-30, 30-45 and 70-112 Hz bands (45-70 Hz holds mains hum) and for each half of the window.
- **Motion.** IMU statistics per axis and of the accelerometer and gyroscope norms.
- **A simulated new wearer.** Each training window gets 4 copies with every EMG channel multiplied by exp(N(0, 0.3)), mimicking different electrode contact.
- **Matching crops.** Test windows are cut from the centre of each guided segment, so training crops cluster around the centre too.
- **Learner.** LightGBM (400 rounds, 15 leaves, class weights), three seeds averaged; the prediction is the arg-max. Inference takes under 2 ms a window on a CPU.

## Validation came first

- **Split:** 7 folds of 4 sessions each, never sharing a session, scoring one centre crop per segment (1,679 windows).
- **Adoption rule, fixed in advance:** a paired bootstrap over sessions. A change was kept only if the 95% interval was above zero and more sessions gained than lost.
- **Saturation:** the last ~15 variants all landed within ±0.01 of each other: finer sub-bands, EMG-IMU coupling, test-time gain averaging and other gradient-boosting learners. The feature family had run out.

## What the leaderboard did

| File | CV | Public | Private |
|---|---|---|---|
| `bag-gain4-noamp` (ours, final pick) | 0.651 | 0.610 | 0.661 |
| Public per-file pipeline (final pick) | – | 0.805 | **0.671** |
| `lgbm-bands-x3` (ours, not picked) | 0.635 | 0.542 | 0.700 |
| `bag-bands-gain4` (ours) | 0.646 | 0.588 | 0.657 |
| Rebalanced to the protocol's class mix (not allowed, analysis only) | 0.717 | 0.716 | 0.656 |

![Public vs private](https://raw.githubusercontent.com/kabartay/vr-calibration-free-emg-challenge-pieeg/main/docs/figures/public_vs_private.png)

*All seven submissions. The per-file pipeline fell from 0.805 to 0.671, and our worst public file became our best private one.*

![CV vs leaderboard](https://raw.githubusercontent.com/kabartay/vr-calibration-free-emg-challenge-pieeg/main/docs/figures/cv_vs_leaderboard.png)

*Our five arg-max models. Private scores land near CV; public scores sit below it.*

## Lessons

1. **Trust a CV that mirrors the test split.** Holding out whole sessions put our private scores near CV. The public board ordered our own files almost at random.
2. **Transductive gains on a small public split are mostly fit to that split.** Per-file adaptation fell from 0.805 to 0.671. Rebalancing to the protocol's class mix fell from 0.716 to 0.656, below the plain arg-max models.
3. **Pick by CV, and blend close models.** `lgbm-bands-x3` and `bag-gain4-noamp` differed by 0.016 CV with an interval through zero, so choosing between them was a coin toss. Averaging the two would have cut that variance; we would do that next time.

## Disclosure

Our second final pick is the output of arsen123's public notebook `aura-emg-batch-csp-source` (Apache-2.0), run through ahmednourallah's public pipeline notebook. It uses per-file statistics of the test inputs (no labels). We did not write it and it is not described above. No external data or pretrained models were used anywhere.
