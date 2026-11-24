# submission Specification

## Purpose
TBD - created by archiving change establish-baseline-pipeline. Update Purpose after archive.

## Requirements

### Requirement: Submission file
`python -m aura submit` SHALL write `submissions/<run>.csv` with header `action_id,gesture`, one row per test action in `sample_submission.csv` order, every gesture one of the six training labels, and no duplicate ids.

#### Scenario: Invalid rows rejected
- **WHEN** a submission with a duplicate id or an unknown label is written
- **THEN** the writer raises and no file is produced
