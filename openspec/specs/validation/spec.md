# validation Specification

## Purpose
TBD - created by archiving change establish-baseline-pipeline. Update Purpose after archive.

## Requirements

### Requirement: Session-disjoint folds
Every training session SHALL belong to one of 7 folds of 4 sessions, fixed by a seeded permutation (seed 20261124), so no window of a held-out session, and no crop of its segments, is used in training that fold.

#### Scenario: Stable folds
- **WHEN** the folds are computed twice, from sessions in any order
- **THEN** the assignment is the same and every fold holds 4 sessions

### Requirement: Metric and adoption rule
Runs SHALL be scored with macro F1 over all six gestures, and a candidate SHALL replace the current pipeline only if the paired bootstrap over sessions (2,000 resamples) puts the 95% interval of the gain above zero and more sessions gain than lose.

#### Scenario: Metric matches scikit-learn
- **WHEN** random predictions are scored
- **THEN** `macro_f1` equals `sklearn.metrics.f1_score(average="macro", labels=range(6))`
