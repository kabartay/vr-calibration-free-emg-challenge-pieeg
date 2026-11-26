# windowing Specification

## Purpose
TBD - created by archiving change establish-baseline-pipeline. Update Purpose after archive.

## Requirements

### Requirement: Test-like training windows
Training windows SHALL be cut from runs of `guided` rows with one label that last at least 1.2 s, as the rows with `t0 <= t < t0 + 1.4 s`, where `t0` is the segment start plus a position fraction of the segment's slack (duration minus 1.4 s); every EMG and IMU channel SHALL then be mean-centred and `t` restarted at 0, as in the test files.

#### Scenario: Segments per session
- **WHEN** every session is cut at one position
- **THEN** each session gives 60 windows (59 for session 25): 839 rest and 168 per gesture in total

#### Scenario: Short rests excluded
- **WHEN** a segment lasts 0.75 s
- **THEN** it gives no window

### Requirement: Centre evaluation windows
Validation SHALL score one window per segment at position 0.5 unless a run states otherwise, because the test windows match centre cuts, and training SHALL default to five crops at positions 0.3, 0.4, 0.5, 0.6 and 0.7 of each segment's slack.

#### Scenario: Crop-position diagnostic
- **WHEN** `scripts/experiments/crop_position.py` runs
- **THEN** position 0.5 has the smallest mean KS distance to the test windows (0.080 on 2026-11-24)

#### Scenario: Default training crops
- **WHEN** `python -m aura cv` runs without `--train-positions`
- **THEN** each test-like segment contributes five crops (8,395 training windows)
