## MODIFIED Requirements

### Requirement: Centre evaluation windows
Validation SHALL score one window per segment at position 0.5 unless a run states otherwise, because the test windows match centre cuts, and training SHALL default to crops concentrated around the centre when that is measured better.

#### Scenario: Crop-position diagnostic
- **WHEN** `scripts/experiments/crop_position.py` runs
- **THEN** position 0.5 has the smallest mean KS distance to the test windows (0.080 on 2026-11-24)
