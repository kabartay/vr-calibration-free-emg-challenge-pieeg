"""Hand-crafted EMG and IMU features of one window, in numpy.

The feature groups are separable so validation can ask which of them survive a new person:

- ``emg_amplitude``: log amplitudes per channel. Strong within a person; electrode contact and arm
  size change them between people.
- ``emg_pattern``: amplitude-free shape of the activity: share of RMS per channel, inter-channel
  correlations, zero crossings, slope changes, Hjorth parameters, spectral shape.
- ``emg_time``: how activity moves within the 1.4 s (onset or release inside the window).
- ``imu``: motion of the forearm and wrist from the centred accelerometer and gyroscope.
- ``emg_cov`` (off by default): log-Euclidean tangent vector of the trace-normalised channel
  covariance, the usual Riemannian feature for cross-subject EMG/EEG; free of overall gain.

The EMG is high-passed by subtracting a centred moving average. The device's raw channels carry large
slow drifts (hundreds of thousands of counts in some sessions) that the per-window centring of the test
files does not remove.

Contents:
    FeatureConfig: Which groups to compute and the filter settings.
    window_features, feature_matrix, feature_names: The features and their column names.
    moving_average, log_covariance: Signal helpers shared with the CNN adapter.
    standardise_within_groups: Per-recording z-scoring (a transductive experiment arm).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Final

import numpy as np

from aura.domain.errors import ConfigError, DataError
from aura.domain.windows import EMG_CHANNELS, IMU_CHANNELS, Window

_EPS: Final[float] = 1e-6
_BANDS_HZ: Final[tuple[tuple[float, float], ...]] = ((0, 10), (10, 25), (25, 45), (45, 70), (70, 125))
_QUARTERS: Final[int] = 4
_MAINS_HZ: Final[tuple[float, float]] = (45.0, 70.0)
_PERCENTILES: Final[tuple[int, ...]] = (10, 25, 50, 75, 90)
_ENVELOPE_ROWS: Final[int] = 25  # about 0.11 s at 225 rows/s

COV_BANDS_HZ: Final[tuple[tuple[float, float], ...]] = ((10, 30), (30, 45), (70, 112))
"""Sub-bands of the band covariances; 45-70 Hz is skipped because it holds 50/60 Hz mains hum."""
FINE_COV_BANDS_HZ: Final[tuple[tuple[float, float], ...]] = ((10, 20), (20, 30), (70, 90), (90, 112))
"""Narrower bands of the ``emg_cov_fine`` filter bank (added to :data:`COV_BANDS_HZ`, mains still skipped)."""
_N_EMG: Final[int] = len(EMG_CHANNELS)


@dataclass(frozen=True)
class FeatureConfig:
    """Which feature groups to compute.

    Attributes:
        emg_amplitude: Log RMS, MAV, waveform length and low-frequency level per channel.
        emg_pattern: Amplitude-free per-channel and cross-channel shape features.
        emg_time: Activity profile over the window's quarters.
        imu: Accelerometer and gyroscope features.
        emg_cov: Matrix logarithm of the trace-normalised 8x8 covariance (36 values).
        emg_cov_low: The same for the low band (the moving average removed by the high-pass, below
            about 25 Hz), which carries movement and slow muscle activity.
        emg_cov_bands: Log-covariance in the sub-bands :data:`COV_BANDS_HZ` (which skip the 50/60 Hz mains
            range) and of the first and second half of the window (5 x 36 values).
        emg_shape: Shape of the activity, aimed at brief, light gestures such as pinch: percentiles of
            |x|/RMS per channel, and the attack/peak/decay of the smoothed envelope (13 + 40 values).
        emg_cov_fine: Log-covariance in the narrower bands :data:`FINE_COV_BANDS_HZ` (4 x 36 values).
        emg_imu_cov: Log-map of the 14x14 correlation matrix of the 8 smoothed EMG envelopes and the
            6 IMU axes (105 values): which muscles work together with which motion. Correlation, so
            free of per-channel EMG gain.
        emg_eigen: Sorted eigenvalue shares of the trace-normalised covariance (rotation-invariant, 8 values).
        exclude_mains: Leave 45-70 Hz (50 and 60 Hz mains hum, a recording-setup cue) out of the spectral
            shares and the median frequency.
        highpass_rows: Moving-average length (rows) subtracted from the EMG; 9 rows at about
            225 rows/s is a high-pass near 25 Hz.
        rows_per_second: Nominal rate used to place the spectral bands.
        own_rate: Place the spectral bands and band-pass filters at each window's own rate,
            ``(n - 1) / duration`` clipped to 150-300 rows/s, instead of the nominal rate. Sessions run at
            165-250 rows/s, so a fixed rate shifts every frequency feature between devices. A
            signal-processing correction, not a gesture cue; disclose if adopted.
    """

    emg_amplitude: bool = True
    emg_pattern: bool = True
    emg_time: bool = True
    imu: bool = True
    emg_cov: bool = False
    emg_cov_low: bool = False
    emg_cov_bands: bool = False
    emg_cov_fine: bool = False
    emg_imu_cov: bool = False
    emg_eigen: bool = False
    emg_shape: bool = False
    exclude_mains: bool = False
    highpass_rows: int = 9
    rows_per_second: float = 225.0
    own_rate: bool = False

    def __post_init__(self) -> None:
        if not (
            self.emg_amplitude
            or self.emg_pattern
            or self.emg_time
            or self.imu
            or self.emg_cov
            or self.emg_cov_low
            or self.emg_cov_bands
            or self.emg_cov_fine
            or self.emg_imu_cov
            or self.emg_eigen
            or self.emg_shape
        ):
            raise ConfigError("FeatureConfig enables no feature group")
        if self.highpass_rows < 1 or self.rows_per_second <= 0:
            raise ConfigError(
                f"highpass_rows must be >= 1 and rows_per_second > 0; got {self.highpass_rows}, {self.rows_per_second}"
            )


def moving_average(x: np.ndarray, k: int) -> np.ndarray:
    """Centred moving average of ``(n, c)`` rows with edge padding, same shape as ``x``."""
    if k <= 1:
        return x.copy()
    pad = k // 2
    padded = np.pad(x, ((pad, k - 1 - pad), (0, 0)), mode="edge")
    csum = np.cumsum(padded, axis=0, dtype=np.float64)
    csum = np.vstack([np.zeros((1, x.shape[1])), csum])
    return (csum[k:] - csum[:-k]) / k


def _hjorth(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hjorth mobility and complexity per channel."""
    d1 = np.diff(x, axis=0)
    d2 = np.diff(d1, axis=0)
    v0, v1, v2 = x.var(axis=0) + _EPS, d1.var(axis=0) + _EPS, d2.var(axis=0) + _EPS
    mobility = np.sqrt(v1 / v0)
    complexity = np.sqrt(v2 / v1) / mobility
    return mobility, complexity


def _crossings(x: np.ndarray, threshold: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Zero-crossing and slope-sign-change rates with an amplitude-relative dead band."""
    n = max(x.shape[0], 1)
    zc = ((x[:-1] * x[1:] < 0) & (np.abs(x[:-1] - x[1:]) > threshold)).sum(axis=0) / n
    d = np.diff(x, axis=0)
    ssc = ((d[:-1] * d[1:] < 0) & ((np.abs(d[:-1]) > threshold) | (np.abs(d[1:]) > threshold))).sum(axis=0) / n
    return zc, ssc


def _band_shares(x: np.ndarray, rate: float, exclude_mains: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Relative power per band and median frequency, per channel (optionally without the mains range)."""
    spec = np.abs(np.fft.rfft(x * np.hanning(x.shape[0])[:, None], axis=0)) ** 2
    freqs = np.fft.rfftfreq(x.shape[0], d=1.0 / rate)
    if exclude_mains:
        spec[(freqs >= _MAINS_HZ[0]) & (freqs < _MAINS_HZ[1])] = 0.0
    total = spec.sum(axis=0) + _EPS
    shares = [spec[(freqs >= lo) & (freqs < hi)].sum(axis=0) / total for lo, hi in _BANDS_HZ]
    cum = np.cumsum(spec, axis=0) / total
    median_freq = freqs[np.argmax(cum >= 0.5, axis=0)]
    return np.concatenate(shares), median_freq


def _quarter_rms(x: np.ndarray) -> np.ndarray:
    """RMS over all channels in each quarter of the window."""
    parts = np.array_split(x, _QUARTERS, axis=0)
    return np.array([np.sqrt(np.mean(p**2)) if p.size else 0.0 for p in parts])


def feature_names(config: FeatureConfig) -> list[str]:
    """Names of the columns :func:`window_features` returns for ``config``, in order."""
    ch = EMG_CHANNELS
    names: list[str] = []
    if config.emg_amplitude:
        for stat in ("log_rms", "log_mav", "log_wl", "log_lowfreq"):
            names += [f"emg_{stat}_{c}" for c in ch]
        names += ["emg_log_rms_mean", "emg_log_rms_max"]
    if config.emg_pattern:
        names += [f"emg_share_{c}" for c in ch]
        names += [f"emg_logratio_{c}" for c in ch]
        names += [f"emg_corr_{a}_{b}" for a, b in combinations(ch, 2)]
        for stat in ("zc", "ssc", "mobility", "complexity", "medfreq"):
            names += [f"emg_{stat}_{c}" for c in ch]
        names += [f"emg_band{b}_{c}" for b in range(len(_BANDS_HZ)) for c in ch]
    if config.emg_time:
        names += [f"emg_q{q}_rel" for q in range(_QUARTERS)]
        names += [f"emg_q{q}_share_{c}" for q in (0, _QUARTERS - 1) for c in ch]
    if config.imu:
        for stat in ("log_std", "log_range", "log_absdiff", "half_delta"):
            names += [f"imu_{stat}_{c}" for c in IMU_CHANNELS]
        names += ["imu_log_acc_norm_std", "imu_log_gyro_norm_std", "imu_log_gyro_norm_max"]
        names += [f"imu_gyro_q{q}_rel" for q in range(_QUARTERS)]
    if config.emg_cov:
        names += [f"emg_logcov_{a}_{b}" for a, b in _upper_pairs(EMG_CHANNELS)]
    if config.emg_cov_low:
        names += [f"emg_logcov_low_{a}_{b}" for a, b in _upper_pairs(EMG_CHANNELS)]
    if config.emg_cov_bands:
        parts = [f"band{lo:g}-{hi:g}" for lo, hi in COV_BANDS_HZ] + ["half1", "half2"]
        names += [f"emg_logcov_{p}_{a}_{b}" for p in parts for a, b in _upper_pairs(EMG_CHANNELS)]
    if config.emg_cov_fine:
        parts = [f"band{lo:g}-{hi:g}" for lo, hi in FINE_COV_BANDS_HZ]
        names += [f"emg_logcov_{p}_{a}_{b}" for p in parts for a, b in _upper_pairs(EMG_CHANNELS)]
    if config.emg_imu_cov:
        joint = tuple(f"env_{c}" for c in EMG_CHANNELS) + IMU_CHANNELS
        names += [f"logcorr_{a}_{b}" for a, b in _upper_pairs(joint)]
    if config.emg_eigen:
        names += [f"emg_eigshare_{i}" for i in range(_N_EMG)]
    if config.emg_shape:
        names += [f"emg_absp{q}_{c}" for q in _PERCENTILES for c in EMG_CHANNELS]
        names += [
            "env_peak_pos", "env_peak_to_mean", "env_cv", "env_rise", "env_decay", "env_min_to_mean",
            "env_above_half", "env_slope",
        ]  # fmt: skip
        names += [f"env_zc_q{q}_rel" for q in range(_QUARTERS)] + ["env_peak_channel_share"]
    return names


def _upper_pairs(channels: tuple[str, ...]) -> list[tuple[str, str]]:
    """Channel pairs of the upper triangle including the diagonal, row by row."""
    n = len(channels)
    return [(channels[i], channels[j]) for i in range(n) for j in range(i, n)]


def normalised_covariance(x: np.ndarray, shrinkage: float = 0.01) -> np.ndarray:
    """Trace-normalised channel covariance of the ``(n, c)`` signal ``x``, shrunk slightly to the identity.

    The shrinkage keeps the matrix positive definite (and its logarithm finite) for flat channels.
    """
    c = np.cov(x.T)
    c = c / (np.trace(c) + _EPS)
    return (1 - shrinkage) * c + shrinkage * np.eye(c.shape[0]) / c.shape[0]


def spd_log_vector(c: np.ndarray) -> np.ndarray:
    """Upper triangle (with diagonal) of logm(c) for a symmetric positive-definite ``c``.

    Off-diagonal entries are scaled by sqrt(2) so the vector's norm equals the matrix's Frobenius norm.
    """
    w, v = np.linalg.eigh(c)
    logm = (v * np.log(np.clip(w, 1e-10, None))) @ v.T
    iu = np.triu_indices(c.shape[0])
    scale = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    return logm[iu] * scale


def log_covariance(x: np.ndarray, shrinkage: float = 0.01) -> np.ndarray:
    """:func:`spd_log_vector` of :func:`normalised_covariance` (the ``emg_cov`` features)."""
    return spd_log_vector(normalised_covariance(x, shrinkage))


def window_rate(window: Window, config: FeatureConfig) -> float:
    """Rows per second used for the window's frequency features (see ``FeatureConfig.own_rate``)."""
    if not config.own_rate or window.duration <= 0:
        return config.rows_per_second
    return float(np.clip((window.n - 1) / window.duration, 150.0, 300.0))


def covariance_set(window: Window, config: FeatureConfig) -> np.ndarray:
    """The covariance matrices behind the ``emg_cov`` and ``emg_cov_bands`` features, ``(k, 8, 8)``.

    Order: high-passed full window (``emg_cov``), then each band of :data:`COV_BANDS_HZ` and the two
    window halves (``emg_cov_bands``). Used by recording-level recentring, which needs the matrices.
    """
    emg = window.emg.astype(np.float64)
    hp = emg - moving_average(emg, config.highpass_rows)
    mats = []
    if config.emg_cov:
        mats.append(normalised_covariance(hp))
    if config.emg_cov_bands:
        centred_emg = emg - emg.mean(axis=0)
        mats += [
            normalised_covariance(band_pass(centred_emg, window_rate(window, config), lo, hi))
            for lo, hi in COV_BANDS_HZ
        ]
        half = hp.shape[0] // 2
        mats += [normalised_covariance(hp[:half]), normalised_covariance(hp[half:])]
    return np.stack(mats) if mats else np.empty((0, _N_EMG, _N_EMG))


def envelope_imu_correlation(hp: np.ndarray, imu: np.ndarray, shrinkage: float = 0.05) -> np.ndarray:
    """Correlation matrix of the smoothed EMG envelopes and the IMU axes, ``(14, 14)``, shrunk to the identity.

    Each channel is standardised first, so the matrix ignores per-channel gain and units; a flat
    channel (zero spread) is left at zero and the shrinkage keeps the matrix positive definite.

    Args:
        hp: ``(n, 8)`` high-passed EMG.
        imu: ``(n, 6)`` IMU rows.
    """
    envelope = np.sqrt(moving_average(hp**2, _ENVELOPE_ROWS))
    x = np.hstack([envelope, imu.astype(np.float64)])
    x = x - x.mean(axis=0)
    x = x / np.maximum(x.std(axis=0), _EPS)
    c = (x.T @ x) / max(x.shape[0], 1)
    return (1 - shrinkage) * c + shrinkage * np.eye(c.shape[0])


def band_pass(x: np.ndarray, rate: float, low: float, high: float) -> np.ndarray:
    """Zero-phase FFT band-pass of ``(n, c)`` rows: keeps ``low <= f < high`` Hz."""
    spec = np.fft.rfft(x, axis=0)
    freqs = np.fft.rfftfreq(x.shape[0], d=1.0 / rate)
    spec[(freqs < low) | (freqs >= high)] = 0.0
    return np.fft.irfft(spec, n=x.shape[0], axis=0)


def eigen_shares(x: np.ndarray) -> np.ndarray:
    """Eigenvalues of the channel covariance, sorted descending, as shares of their sum."""
    w = np.clip(np.linalg.eigvalsh(np.cov(x.T)), 0.0, None)[::-1]
    return w / (w.sum() + _EPS)


def shape_features(hp: np.ndarray) -> np.ndarray:
    """Amplitude-free shape of a high-passed ``(n, 8)`` window (see ``FeatureConfig.emg_shape``)."""
    rms = np.sqrt(np.mean(hp**2, axis=0)) + _EPS
    absp = (np.percentile(np.abs(hp), _PERCENTILES, axis=0) / rms).ravel()
    env = np.sqrt(moving_average((hp**2).mean(axis=1, keepdims=True), _ENVELOPE_ROWS)[:, 0] + _EPS)
    mean, peak = env.mean() + _EPS, env.max() + _EPS
    n = len(env)
    k = max(n // 4, 1)
    pos = int(env.argmax())
    slope = np.polyfit(np.linspace(0, 1, n), env / mean, 1)[0] if n > 2 else 0.0
    parts = np.array_split(hp, _QUARTERS, axis=0)
    zc = np.array([((p[:-1] * p[1:]) < 0).mean() if len(p) > 1 else 0.0 for p in parts])
    zc_rel = zc / (zc.mean() + _EPS)
    peak_rows = hp[max(pos - _ENVELOPE_ROWS, 0) : pos + _ENVELOPE_ROWS]
    peak_rms = np.sqrt(np.mean(peak_rows**2, axis=0)) + _EPS
    env_stats = np.array([
        pos / max(n - 1, 1), peak / mean, env.std() / mean, (peak - env[:k].mean()) / peak,
        (peak - env[-k:].mean()) / peak, env.min() / mean, float((env > peak / 2).mean()), slope,
    ])  # fmt: skip
    return np.concatenate([absp, env_stats, zc_rel, [peak_rms.max() / peak_rms.sum()]])


def window_features(window: Window, config: FeatureConfig) -> np.ndarray:
    """Compute the configured features of one window.

    Args:
        window: A mean-centred window (see :func:`aura.domain.windows.centred`).
        config: Feature groups and filter settings.

    Returns:
        ``float32`` vector, columns as in :func:`feature_names`.
    """
    emg = window.emg.astype(np.float64)
    low = moving_average(emg, config.highpass_rows)
    hp = emg - low
    rms = np.sqrt(np.mean(hp**2, axis=0)) + _EPS
    out: list[np.ndarray] = []
    if config.emg_amplitude:
        mav = np.mean(np.abs(hp), axis=0) + _EPS
        wl = np.mean(np.abs(np.diff(hp, axis=0)), axis=0) + _EPS
        low_std = low.std(axis=0) + _EPS
        log_rms = np.log(rms)
        out += [log_rms, np.log(mav), np.log(wl), np.log(low_std), np.array([log_rms.mean(), log_rms.max()])]
    if config.emg_pattern:
        share = rms / rms.sum()
        log_rms = np.log(rms)
        corr = np.corrcoef(hp.T) if hp.shape[0] > 2 else np.zeros((_N_EMG, _N_EMG))
        corr = np.nan_to_num(corr)[np.triu_indices(_N_EMG, k=1)]
        zc, ssc = _crossings(hp, 0.1 * rms)
        mobility, complexity = _hjorth(hp)
        bands, median_freq = _band_shares(hp, window_rate(window, config), config.exclude_mains)
        out += [share, log_rms - log_rms.mean(), corr, zc, ssc, mobility, complexity, median_freq, bands]
    if config.emg_time:
        q = _quarter_rms(hp)
        out.append(np.log(q + _EPS) - np.log(q.mean() + _EPS))
        parts = np.array_split(hp, _QUARTERS, axis=0)
        for p in (parts[0], parts[-1]):
            pr = np.sqrt(np.mean(p**2, axis=0)) + _EPS if p.size else np.full(_N_EMG, _EPS)
            out.append(pr / pr.sum())
    if config.imu:
        imu = window.imu.astype(np.float64)
        half = imu.shape[0] // 2
        half_delta = imu[half:].mean(axis=0) - imu[:half].mean(axis=0) if half else np.zeros(len(IMU_CHANNELS))
        acc_norm = np.linalg.norm(imu[:, :3], axis=1)
        gyro_norm = np.linalg.norm(imu[:, 3:], axis=1)
        gq = _quarter_rms(gyro_norm[:, None])
        out += [
            np.log(imu.std(axis=0) + _EPS),
            np.log(np.ptp(imu, axis=0) + _EPS),
            np.log(np.mean(np.abs(np.diff(imu, axis=0)), axis=0) + _EPS),
            half_delta,
            np.array([np.log(acc_norm.std() + _EPS), np.log(gyro_norm.std() + _EPS), np.log(gyro_norm.max() + _EPS)]),
            np.log(gq + _EPS) - np.log(gq.mean() + _EPS),
        ]
    if config.emg_cov:
        out.append(log_covariance(hp))
    if config.emg_cov_low:
        out.append(log_covariance(low - low.mean(axis=0)))
    if config.emg_cov_bands:
        centred_emg = emg - emg.mean(axis=0)
        for lo, hi in COV_BANDS_HZ:
            out.append(log_covariance(band_pass(centred_emg, window_rate(window, config), lo, hi)))
        half = hp.shape[0] // 2
        out += [log_covariance(hp[:half]), log_covariance(hp[half:])]
    if config.emg_cov_fine:
        centred_emg = emg - emg.mean(axis=0)
        for lo, hi in FINE_COV_BANDS_HZ:
            out.append(log_covariance(band_pass(centred_emg, window_rate(window, config), lo, hi)))
    if config.emg_imu_cov:
        out.append(spd_log_vector(envelope_imu_correlation(hp, window.imu)))
    if config.emg_eigen:
        out.append(eigen_shares(hp))
    if config.emg_shape:
        out.append(shape_features(hp))
    return np.concatenate(out).astype(np.float32)


def feature_matrix(windows: list[Window], config: FeatureConfig) -> np.ndarray:
    """Stack :func:`window_features` for many windows into ``(len(windows), n_features)``.

    Raises:
        DataError: If ``windows`` is empty.
    """
    if not windows:
        raise DataError("cannot build a feature matrix from zero windows")
    return np.stack([window_features(w, config) for w in windows])


def standardise_within_groups(x: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Z-score every column within each group (session for training, file for test).

    This uses statistics of a whole recording, which the rules allow but require winners to disclose
    (section 9), and which a live device would only have after a short warm-up. It is an experiment
    arm, never on by default.
    """
    if x.ndim != 2 or len(groups) != len(x):
        raise DataError(f"x must be 2-D with one group per row; got x {x.shape}, groups {len(groups)}")
    out = np.empty_like(x, dtype=np.float32)
    for g in np.unique(groups):
        m = groups == g
        mu = x[m].mean(axis=0)
        sd = x[m].std(axis=0) + _EPS
        out[m] = (x[m] - mu) / sd
    return out


def _eta_squared(x: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Share of each column's variance explained by the group means of ``codes``."""
    total = x.var(axis=0) + _EPS
    between = np.zeros(x.shape[1])
    for c in np.unique(codes):
        m = codes == c
        between += m.mean() * (x[m].mean(axis=0) - x.mean(axis=0)) ** 2
    return between / total


def session_robust_columns(x: np.ndarray, labels: np.ndarray, groups: np.ndarray, drop: float) -> np.ndarray:
    """Indices of the columns to keep after dropping the most session-dependent ``drop`` fraction.

    A column's session dependence is the variance share explained by the session minus the share
    explained by the gesture (both eta squared, computed on training data only). Columns that mostly
    say who is wearing the band, rather than what the hand does, are dropped.

    Raises:
        ConfigError: If ``drop`` is outside ``[0, 1)``.
    """
    if not 0 <= drop < 1:
        raise ConfigError(f"drop must be in [0, 1); got {drop}")
    score = _eta_squared(x, groups) - _eta_squared(x, labels)
    n_keep = x.shape[1] - round(drop * x.shape[1])
    return np.sort(np.argsort(score)[:n_keep])
