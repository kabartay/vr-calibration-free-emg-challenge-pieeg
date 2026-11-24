import numpy as np
from sklearn.metrics import f1_score

from aura.domain.metric import macro_f1, paired_bootstrap


def test_macro_f1_matches_sklearn_over_all_six_labels():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 6, 300)
    p = np.where(rng.random(300) < 0.6, y, rng.integers(0, 6, 300))
    assert np.isclose(macro_f1(y, p), f1_score(y, p, average="macro", labels=range(6)))


def test_missing_class_counts_as_zero():
    y = np.array([0, 0, 1, 1])
    assert np.isclose(macro_f1(y, y), 2 / 6)


def test_paired_bootstrap_detects_a_clear_gain():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 6, 600)
    groups = np.repeat(np.arange(12), 50)
    base = np.where(rng.random(600) < 0.4, y, (y + 1) % 6)
    new = np.where(rng.random(600) < 0.8, y, (y + 1) % 6)
    result = paired_bootstrap(y, base, new, groups, n_resamples=300)
    assert result.gain > 0.2 and result.low > 0 and result.adopt
    same = paired_bootstrap(y, base, base, groups, n_resamples=50)
    assert same.gain == 0 and not same.adopt
