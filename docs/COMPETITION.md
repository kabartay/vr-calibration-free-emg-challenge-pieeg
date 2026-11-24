# Competition facts

Source: the competition pages, fetched 2026-11-24 with
`kaggle competitions pages list --content --format json vr-calibration-free-emg-challenge-pieeg` into
`refs/pages/` (not in git). Re-fetch if in doubt; organisers may update them.

## Task and metric

- Predict one gesture per test action: `rest`, `fist`, `open`, `pinch`, `point`, `thumb-up`.
- A test action is a window of at most 1.4 s of EMG (8 channels) and IMU (accelerometer + gyroscope),
  every channel mean-centred per action, `t` restarting at 0.
- Metric: macro F1 over the six classes, every class weighted equally.
- The test set holds people whose recordings are not in the training set.
- Submission: `action_id,gesture`, one row per test action, in `sample_submission.csv` order. The
  Evaluation page shows `ID,gesture`; the sample file, which the same page says to follow, has
  `action_id`. We follow the sample.
- Public/private leaderboard split: not stated.

## Timeline

| Date | Event |
|---|---|
| 2026-10-29 | Dataset version 2 (current) |
| 2026-12-01 00:00 UTC | Final submission deadline (`kaggle competitions list`) |
| after the end | Top models verified live on the Aura device with new users |

The entry and team-merger deadlines are not listed by the CLI; check the Timeline page before 2026-11-30.

## Limits

- 5 submissions a day, 2 final picks; teams of up to 5. We entered (`userHasEntered: True`).
- Not a code competition: the CSV is uploaded directly. No run-time limit.

## Rules that shape the pipeline

- Inputs: EMG, IMU or both. Participant and recording identifiers may organise data and validation
  splits but **must not be predictive features**. Gesture annotations and annotation-derived fields
  (`label`, `label_source`, `optical_*`, `handedness`, finger curls, `pinch`, `openness`, `thumb_up`)
  are **never inputs**. `roll`, `pitch`, `yaw` are absent from the test files.
- No manual labelling or correction of test predictions; no training on hand-labelled test examples.
- External data and pretrained models: allowed if public, free and licensed for the use, and **must be
  disclosed in a public discussion before the entry deadline**. We use none so far.
- No private sharing of code, models or derived data outside the team. Public notebooks and discussion
  posts are allowed if they carry no restricted data.
- Competition data: competition use only; never redistribute it.
- Winners must describe "any use of future samples, whole-recording statistics, or batch processing that
  would affect live operation". Per-test-file normalisation is therefore allowed but must be disclosed,
  and it would not survive the live check on the device. See DESIGN, decision on transductive arms.

## Prize and licence

- Prize: 1,000 (currency not stated) for 1st and certificates for 2nd and 3rd on the Prizes page; the
  rules page lists 1,000 / 750 / 500. The pages disagree.
- Winners grant the sponsor (PiEEG, UK) a worldwide, non-exclusive, perpetual, irrevocable, royalty-free,
  transferable and sublicensable licence to the delivered code and weights, and must deliver training
  and inference code, weights, preprocessing, environment, model description, validation strategy,
  hyperparameters, a list of third-party components with licences, hardware and run times.
- Our code is MIT (`LICENSE`); dependencies are permissive (numpy, pandas, scikit-learn BSD;
  LightGBM MIT; PyTorch BSD-style; pyarrow Apache-2.0; python-calamine MIT).
