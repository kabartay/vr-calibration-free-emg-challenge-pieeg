import numpy as np

from aura.domain.alignment import inverse_sqrt, log_euclidean_mean, recentred_log_vectors
from aura.domain.features import FeatureConfig, covariance_set, log_covariance, spd_log_vector
from aura.domain.windows import Window


def _spd(rng, c=4):
    a = rng.normal(size=(c, c))
    return a @ a.T + c * np.eye(c)


def test_mean_of_identical_matrices_is_that_matrix():
    rng = np.random.default_rng(0)
    m = _spd(rng)
    assert np.allclose(log_euclidean_mean(np.stack([m, m, m])), m)
    assert np.allclose(inverse_sqrt(m) @ m @ inverse_sqrt(m), np.eye(4), atol=1e-8)


def test_recentring_removes_a_shared_recording_transform():
    rng = np.random.default_rng(1)
    base = np.stack([_spd(rng) for _ in range(6)])
    a = np.linalg.cholesky(_spd(rng))
    moved = np.einsum("ij,njk,lk->nil", a, base, a)
    covs = np.concatenate([base, moved])[:, None]
    groups = np.repeat([0, 1], 6)
    v = recentred_log_vectors(covs, groups)
    raw = np.stack([spd_log_vector(c[0]) for c in covs])
    assert v.shape == (12, 10)
    gap_before = np.linalg.norm(raw[:6].mean(0) - raw[6:].mean(0))
    gap_after = np.linalg.norm(v[:6].mean(0) - v[6:].mean(0))
    assert gap_after < 0.25 * gap_before


def test_covariance_set_matches_the_log_features():
    rng = np.random.default_rng(2)
    w = Window(rng.normal(size=(300, 8)), rng.normal(size=(300, 6)), np.linspace(0, 1.39, 300))
    mats = covariance_set(w, FeatureConfig(emg_cov=True, emg_cov_bands=True))
    assert mats.shape == (6, 8, 8)
    from aura.domain.features import moving_average

    hp = w.emg - moving_average(w.emg, 9)
    assert np.allclose(spd_log_vector(mats[0]), log_covariance(hp))
