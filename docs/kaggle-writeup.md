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
Links: the GitHub repo. Files: none (weights are derived from the competition data and stay private).
-->

## Summary

A LightGBM classifier on hand-crafted features of each 1.4 s window, classified one window at a time: no calibration, no per-file statistics, no test-time adaptation.

- **Private LB 0.671**, from our second pick (a public per-file pipeline, disclosed below). Our own model scored **0.661**.
- **7-fold session-disjoint CV 0.651** for our own model, 0.010 from its private score. Its public score was 0.610.
- **No external data and no pretrained model.**

Code and the design log with every run, failures included: https://github.com/kabartay/vr-calibration-free-emg-challenge-pieeg

![Pipeline](https://raw.githubusercontent.com/kabartay/vr-calibration-free-emg-challenge-pieeg/main/docs/figures/pipeline.png)
*Each window is classified on its own. Gain augmentation is used in training only.*

## The model

- **Features (numpy only):**
  - EMG pattern features that do not depend on amplitude: RMS shares, inter-channel correlations, zero crossings, Hjorth parameters and spectral band shares.
  - IMU motion statistics.
  - Log-Euclidean tangent vectors of trace-normalised 8×8 EMG covariances. They cover the 10-30, 30-45 and 70-112 Hz bands (45-70 Hz holds mains hum) and each half of the window.
- **Wearer invariance:** absolute EMG amplitude features are left out. Every training window also gets 4 copies, with each EMG channel multiplied by exp(N(0, 0.3)), to mimic a new wearer's electrode contact.
- **Crops:** test windows are cut from the centre of each guided segment, so training crops cluster around the centre too.
- **Learner:** LightGBM, 400 rounds, 15 leaves, class weights, three seeds averaged; the prediction is the arg-max.

## Validation came first

- **Split:** 7 folds of 4 sessions each, scoring one centre crop per segment (1,679 windows).
- **Adoption rule, fixed in advance:** a paired bootstrap over sessions. A change was adopted only if the 95% interval was above zero and more sessions gained than lost.
- **Saturation:** about 15 later variants all landed within ±0.01 of each other. They included fine sub-bands, EMG-IMU coupling, test-time gain averaging and other gradient-boosting learners.

## Final picks and what happened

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

- **CV predicted private; the public split did not.** The public board ordered our own files almost at random.
- **Per-file adaptation did not transfer.** It looked like a large gain on public, then fell to 0.671 on private. Protocol rebalancing lost even more: its private score of 0.656 is below the plain arg-max models.
- **Pick by CV, and blend close models.** `lgbm-bands-x3` against `bag-gain4-noamp` was a 0.016 CV difference whose interval crossed zero, so the choice between them was a coin toss. Averaging the two would have cut that variance.

## Disclosure

Our second final pick is the output of a public notebook that uses per-file statistics of the test inputs (no labels). The notebook is [aura-emg-batch-csp-source](https://www.kaggle.com/code/arsen123/aura-emg-batch-csp-source) by arsen123 (Apache-2.0), run through ahmednourallah's public pipeline notebook. We did not write it, and it is not described above.
