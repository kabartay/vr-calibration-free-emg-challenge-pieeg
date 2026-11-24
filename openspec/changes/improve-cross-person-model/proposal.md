## Why

The first honest baseline (`lgbm`, centre evaluation) scores 0.5465 macro F1 across sessions, with five
sessions near 0.15 and pinch at F1 0.18. The test holds new people, so the gain has to come from what
generalises across people: training windows that look like the test, amplitude-free representations,
and models that average out person-specific cues.

## What Changes

- Training crop positions concentrated around the centre (the test windows are centre cuts).
- Feature-group ablations (amplitude-free EMG, EMG only, IMU only) and a covariance tangent-space group.
- CNN variants (crops, channel rotation, EMG only) and seed averaging.
- Probability blend of the best LightGBM and CNN runs.
- Transductive arms measured and labelled: per-file balanced decision, per-file feature standardisation.

## Non-goals

- No external data or pretrained models (would need a public disclosure before the entry deadline).
- No transductive arm in a submission without the owner's yes.

## Falsified by

A candidate is rejected if the paired bootstrap over sessions against the current best run has a 95%
interval reaching zero or below, or at least as many sessions lose as gain.

## Cost

LightGBM arms 3-5 min each on 4 threads; CNN arms about 15-30 min each on MPS. No paid compute.
