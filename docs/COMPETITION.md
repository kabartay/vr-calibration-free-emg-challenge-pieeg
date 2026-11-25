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

## Host rulings in the discussion forum (binding; fetched 2026-11-25 into `refs/discussion/`)

From the PiEEG posts of 2026-10-29 (v2 release), 2026-11-04 (test_3 fix) and 2026-11-13 (FAQ):

- **Dataset v2 only.** v1 test data is forbidden in any form, including mapping v2 actions back to v1.
- **test_3 / train_23 overlap**: the 60 overlapping actions are excluded from scoring. Do not use the
  overlap, not even to identify those rows; treat test_3 as one file. (Reported by another participant
  on 2026-11-03.)
- **Not allowed**: using the protocol's class counts or proportions (forcing 6 repetitions per gesture,
  equal-count assignment, **rebalancing, priors**); window length, sample count or other recording
  artefacts as gesture cues; the overlap; v1.
- **Allowed, disclose in the write-up**: EMG and IMU features of the v2 columns; per-file statistics of
  test inputs (per-file normalisation); public external data and pretrained models listed in Discussion
  before the deadline.
- **Final validation**: prize-eligible teams share code that reproduces the submission from train and v2
  test only; top models are tested live on the device with new users; "each 1.4 s window is classified
  independently, with no warm-up or calibration". Models relying on leaks or shortcuts may be
  disqualified. Ranking and prizes come from the private leaderboard, subject to verification.
- **Prizes** (FAQ): 1st USD 1,000; 2nd and 3rd certificates.
- The host account's direct messages are off; participants report privately by other channels or in
  topic comments.

Consequence for us: the `balanced` decision (Sinkhorn to the protocol mix) is a prohibited prior. It
stays in the code for analysis only and the CLI refuses it for submission files.

## Prize and licence

- Prize: 1,000 (currency not stated) for 1st and certificates for 2nd and 3rd on the Prizes page; the
  rules page lists 1,000 / 750 / 500. The pages disagree.
- Winners grant the sponsor (PiEEG, UK) a worldwide, non-exclusive, perpetual, irrevocable, royalty-free,
  transferable and sublicensable licence to the delivered code and weights, and must deliver training
  and inference code, weights, preprocessing, environment, model description, validation strategy,
  hyperparameters, a list of third-party components with licences, hardware and run times.
- Our code is MIT (`LICENSE`); dependencies are permissive (numpy, pandas, scikit-learn BSD;
  LightGBM MIT; PyTorch BSD-style; pyarrow Apache-2.0; python-calamine MIT).
