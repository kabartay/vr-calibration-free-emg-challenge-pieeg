# submission Specification

## Purpose
TBD - created by archiving change establish-baseline-pipeline. Update Purpose after archive.

## Requirements

### Requirement: Submission file
`python -m aura submit` SHALL write `submissions/<run>.csv` with header `action_id,gesture`, one row per test action in `sample_submission.csv` order, every gesture one of the six training labels, and no duplicate ids.

#### Scenario: Invalid rows rejected
- **WHEN** a submission with a duplicate id or an unknown label is written
- **THEN** the writer raises and no file is produced

### Requirement: Rule-compliant decisions only
Submission files SHALL use the per-window arg-max decision; rebalancing to the protocol's class counts (`balanced`) SHALL be refused for submissions, per the host FAQ of 2026-11-13.

#### Scenario: Balanced decision refused
- **WHEN** `python -m aura submit --model lgbm --decision balanced` runs
- **THEN** argument parsing fails and no file is written

### Requirement: Saved models reproduce the submission
`python -m aura train` SHALL save a LightGBM preset's boosters and configuration, and `python -m aura predict` on that folder SHALL reproduce the submission written by `submit` for the same preset and seed.

#### Scenario: bag-gain4-noamp
- **WHEN** `train --model bag-gain4-noamp` then `predict --model-dir models/bag-gain4-noamp` run
- **THEN** the written CSV is identical to `submissions/bag-gain4-noamp.csv` (checked 2026-11-25)

### Requirement: Single-window prediction
`GesturePredictor.predict(emg, imu)` SHALL classify one raw window on its own, applying only the test-file preprocessing (per-channel mean removal) and keeping no state between calls.

#### Scenario: Offsets do not matter
- **WHEN** a constant is added to every EMG and IMU channel of a window
- **THEN** the predicted gesture and probabilities are unchanged
