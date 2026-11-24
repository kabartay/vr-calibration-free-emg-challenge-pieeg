"""Where inside a segment were the test windows cut?

The data page says only that each test action is a 1.4 s window. A gesture segment lasts about 3 s,
so a window from its start holds the onset of the movement, one from its end holds steady state (or
the release). We compare the within-window time profile of the test windows with training crops cut at
several positions. The profile features (activity per quarter, relative to the window mean) do not
depend on the person's amplitude, so the person shift affects them least.

For each position the script prints, over the 1,679 test-like segments (50% rest, like the test), the
mean of each profile feature, and the Kolmogorov-Smirnov distance between test and training
distributions. The position with the smallest distances is the most test-like.

Usage: .venv/bin/python scripts/experiments/crop_position.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

from aura.adapters.sessions import ParquetSessions
from aura.domain.features import FeatureConfig, feature_matrix, feature_names
from aura.domain.windows import CropPlan

POSITIONS = (0.0, 0.1, 0.25, 0.4, 0.45, 0.5, 0.55, 0.6, 0.75, 1.0)
PROFILE = ("emg_q0_rel", "emg_q1_rel", "emg_q2_rel", "emg_q3_rel", "imu_gyro_q0_rel", "imu_gyro_q3_rel")


def main() -> None:
    """Print the profile comparison."""
    source = ParquetSessions(Path("data/parquet"), Path("data/raw/sample_submission.csv"))
    config = FeatureConfig(emg_amplitude=False, emg_pattern=False)
    names = feature_names(config)
    cols = [names.index(c) for c in PROFILE]
    test = feature_matrix(source.test().windows, config)[:, cols]
    print("position  " + "  ".join(f"{c:>16}" for c in PROFILE) + "   mean KS")
    print("test      " + "  ".join(f"{v:16.3f}" for v in test.mean(0)))
    for p in POSITIONS:
        train = feature_matrix(source.train(CropPlan(positions=(p,))).windows, config)[:, cols]
        ks = [ks_2samp(test[:, j], train[:, j]).statistic for j in range(len(cols))]
        print(f"{p:<8}  " + "  ".join(f"{v:16.3f}" for v in train.mean(0)) + f"   {np.mean(ks):.3f}")
        print("   KS     " + "  ".join(f"{v:16.3f}" for v in ks))


if __name__ == "__main__":
    main()
