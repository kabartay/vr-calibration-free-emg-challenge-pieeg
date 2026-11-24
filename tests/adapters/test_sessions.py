"""Facts about the competition files that the pipeline relies on (skipped without data/parquet)."""

from pathlib import Path

import numpy as np
import pytest

from aura.adapters.sessions import ParquetSessions
from aura.domain.windows import CropPlan

PARQUET = Path("data/parquet")
pytestmark = [pytest.mark.data, pytest.mark.skipif(not (PARQUET / "train_1.parquet").exists(), reason="no data")]


@pytest.fixture(scope="module")
def source():
    return ParquetSessions(PARQUET, Path("data/raw/sample_submission.csv"))


def test_sixty_test_like_segments_per_session(source):
    ws = source.train(CropPlan(positions=(0.0,)))
    per_session = np.bincount(ws.groups)[1:]
    assert len(per_session) == 28 and per_session.min() >= 59 and per_session.max() == 60
    assert np.bincount(ws.labels).tolist() == [839, 168, 168, 168, 168, 168]


def test_test_set_in_sample_order(source):
    test = source.test()
    assert len(test) == 348 and test.ids[0] == "a0000" and test.ids[-1] == "a0347"
    assert np.bincount(test.groups)[1:].tolist() == [60, 58, 110, 60, 60]
    assert max(w.duration for w in test.windows) < 1.4
