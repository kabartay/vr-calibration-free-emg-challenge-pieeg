import numpy as np

from aura.domain.features import FeatureConfig, feature_names, standardise_within_groups, window_features
from aura.domain.windows import Window, centred


def _window(scale: float = 1.0, seed: int = 0) -> Window:
    rng = np.random.default_rng(seed)
    n = 300
    emg = rng.normal(0, 50, (n, 8)) * np.linspace(1, 3, 8) + np.linspace(0, 1e5, n)[:, None]
    return centred(Window(emg * scale, rng.normal(0, 0.1, (n, 6)), np.linspace(0, 1.39, n)))


def test_names_match_vector_for_every_group_combination():
    for config in (
        FeatureConfig(),
        FeatureConfig(imu=False),
        FeatureConfig(emg_amplitude=False, emg_pattern=False, emg_time=False),
        FeatureConfig(emg_cov=True),
        FeatureConfig(emg_cov=True, emg_cov_low=True),
        FeatureConfig(emg_cov_bands=True, emg_eigen=True, exclude_mains=True),
        FeatureConfig(emg_shape=True),
        FeatureConfig(emg_cov_fine=True, emg_imu_cov=True),
    ):
        assert window_features(_window(), config).shape == (len(feature_names(config)),)


def test_pattern_and_time_features_ignore_emg_gain():
    config = FeatureConfig(emg_amplitude=False, imu=False)
    assert np.allclose(window_features(_window(1.0), config), window_features(_window(7.0), config), atol=1e-4)


def test_amplitude_features_shift_by_log_gain():
    config = FeatureConfig(emg_pattern=False, emg_time=False, imu=False)
    a, b = window_features(_window(1.0), config), window_features(_window(np.e), config)
    assert np.allclose(b[:8] - a[:8], 1.0, atol=1e-4)


def test_drift_is_removed_by_the_high_pass():
    config = FeatureConfig(emg_pattern=False, emg_time=False, imu=False)
    log_rms = window_features(_window(), config)[:8]
    assert np.all(log_rms < np.log(50 * 3 * 1.5))


def test_standardise_within_groups():
    x = np.arange(12, dtype=float).reshape(6, 2)
    z = standardise_within_groups(x, np.array([0, 0, 0, 1, 1, 1]))
    assert np.allclose(z[:3].mean(0), 0) and np.allclose(z[3:].mean(0), 0)


def test_log_covariance_ignores_gain():
    config = FeatureConfig(emg_amplitude=False, emg_pattern=False, emg_time=False, imu=False, emg_cov=True)
    assert np.allclose(window_features(_window(1.0), config), window_features(_window(5.0), config), atol=1e-4)


def test_band_features_ignore_gain_and_band_pass_keeps_band():
    config = FeatureConfig(
        emg_amplitude=False, emg_pattern=False, emg_time=False, imu=False, emg_cov_bands=True, emg_eigen=True
    )
    assert np.allclose(window_features(_window(1.0), config), window_features(_window(3.0), config), atol=1e-4)
    from aura.domain.features import band_pass

    n, rate = 450, 225.0
    t = np.arange(n) / rate
    x = (np.sin(2 * np.pi * 20 * t) + np.sin(2 * np.pi * 80 * t))[:, None]
    y = band_pass(x, rate, 10, 30)
    assert np.allclose(y[:, 0], np.sin(2 * np.pi * 20 * t), atol=1e-6)


def test_shape_features_ignore_gain():
    config = FeatureConfig(emg_amplitude=False, emg_pattern=False, emg_time=False, imu=False, emg_shape=True)
    assert np.allclose(window_features(_window(1.0), config), window_features(_window(4.0), config), atol=1e-4)


def test_own_rate_uses_the_window_rate():
    from aura.domain.features import window_rate

    w = _window()
    assert window_rate(w, FeatureConfig()) == 225.0
    assert abs(window_rate(w, FeatureConfig(own_rate=True)) - 299 / 1.39) < 1e-9


def test_session_robust_columns_drop_the_session_column():
    from aura.domain.features import session_robust_columns

    rng = np.random.default_rng(5)
    groups, labels = np.repeat(np.arange(4), 30), np.tile(np.arange(6), 20)
    x = np.column_stack([labels + rng.normal(0, 0.3, 120), groups + rng.normal(0, 0.3, 120), rng.normal(size=120)])
    assert session_robust_columns(x, labels, groups, 1 / 3).tolist() == [0, 2]


def test_fine_band_and_envelope_imu_features_ignore_per_channel_gain():
    from aura.domain.windows import with_emg_gains

    config = FeatureConfig(emg_amplitude=False, emg_pattern=False, emg_time=False, imu=False, emg_cov_fine=True,
                           emg_imu_cov=True)  # fmt: skip
    window = _window()
    gains = np.exp(np.random.default_rng(1).normal(0, 0.5, 8))
    plain = window_features(window, config)
    assert np.isfinite(plain).all()
    fine = 4 * 36
    # The joint correlation matrix is free of per-channel gain; band covariances only of a common gain.
    assert np.allclose(plain[fine:], window_features(with_emg_gains(window, gains), config)[fine:], atol=1e-4)
    assert np.allclose(plain, window_features(_window(5.0), config), atol=1e-4)
