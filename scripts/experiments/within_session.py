"""How separable are the gestures within one person, and does window metadata depend on the class?

1. Within-session ceiling: for each session, leave-one-segment-out logistic regression on that session's
   own centre windows (features standardised within the session). This is what a model calibrated on the
   person could reach, an upper bound for any per-file adaptation of the test set.
2. Metadata by class: rows, duration, rows per second, fresh IMU samples per window, on the centre
   windows. A class-dependent artefact of how windows were cut would show here.

Usage: .venv/bin/python scripts/experiments/within_session.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut, cross_val_predict

from aura.adapters.sessions import ParquetSessions
from aura.domain.features import FeatureConfig, feature_matrix, standardise_within_groups
from aura.domain.labels import GESTURES
from aura.domain.metric import macro_f1
from aura.domain.windows import CropPlan


def main() -> None:
    """Print the within-session ceiling and the metadata table."""
    source = ParquetSessions(Path("data/parquet"), Path("data/raw/sample_submission.csv"))
    ev = source.train(CropPlan(positions=(0.5,)))
    y, g = ev.require_labels(), ev.groups
    for name, config in (("cov", FeatureConfig(emg_cov=True)), ("emg_only", FeatureConfig(imu=False, emg_cov=True))):
        x = standardise_within_groups(feature_matrix(ev.windows, config), g)
        pred = np.empty_like(y)
        for s in np.unique(g):
            m = g == s
            model = LogisticRegression(C=0.1, max_iter=3000)
            pred[m] = cross_val_predict(model, x[m], y[m], cv=LeaveOneOut())
        per_session = [macro_f1(y[g == s], pred[g == s]) for s in np.unique(g)]
        print(f"within-session {name}: macro F1 {macro_f1(y, pred):.4f}; sessions min {min(per_session):.3f} "
              f"median {np.median(per_session):.3f}")  # fmt: skip
    meta = pd.DataFrame(
        {
            "label": [GESTURES[c] for c in y],
            "rows": [w.n for w in ev.windows],
            "duration": [w.duration for w in ev.windows],
        }
    )
    meta["rows_per_s"] = meta.rows / meta.duration
    print(meta.groupby("label")[["rows", "duration", "rows_per_s"]].describe().round(3).T.to_string())


if __name__ == "__main__":
    main()
