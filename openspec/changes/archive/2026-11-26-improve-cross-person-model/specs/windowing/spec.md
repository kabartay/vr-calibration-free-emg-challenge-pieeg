## MODIFIED Requirements

### Requirement: Centre evaluation windows
Validation SHALL score one window per segment at position 0.5 unless a run states otherwise, because the test windows match centre cuts, and training SHALL default to five crops at positions 0.3, 0.4, 0.5, 0.6 and 0.7 of each segment's slack.

#### Scenario: Crop-position diagnostic
- **WHEN** `scripts/experiments/crop_position.py` runs
- **THEN** position 0.5 has the smallest mean KS distance to the test windows (0.080 on 2026-11-24)

#### Scenario: Default training crops
- **WHEN** `python -m aura cv` runs without `--train-positions`
- **THEN** each test-like segment contributes five crops (8,395 training windows)
