"""Recording-level recentring of covariance matrices (Riemannian alignment).

Each recording (a training session, a test file) gets a reference: the log-Euclidean mean of its windows'
covariance matrices. Every window's covariance is whitened by that reference, ``R^-1/2 C R^-1/2``, before
the matrix logarithm, so what is left is how a window differs from the wearer's own average: the
standard cross-subject alignment for EMG and EEG.

This uses statistics of a whole recording. The host allows per-file statistics of test inputs with
disclosure (FAQ 2026-11-13), but a single live window has no recording to align to, so it cannot run in
the live check. Experiment arm only; never adopted without the owner's decision (DESIGN 5.12).

Contents:
    log_euclidean_mean: Mean of SPD matrices in the log domain.
    inverse_sqrt: ``R^-1/2`` of an SPD matrix.
    recentred_log_vectors: Per-recording whitening, then :func:`spd_log_vector`.
"""

from __future__ import annotations

import numpy as np

from aura.domain.errors import DataError
from aura.domain.features import spd_log_vector


def _logm(c: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eigh(c)
    return (v * np.log(np.clip(w, 1e-10, None))) @ v.T


def _expm(s: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eigh(s)
    return (v * np.exp(w)) @ v.T


def log_euclidean_mean(mats: np.ndarray) -> np.ndarray:
    """``expm(mean(logm(C_i)))`` of ``(m, c, c)`` SPD matrices."""
    if mats.ndim != 3 or len(mats) == 0:
        raise DataError(f"need a non-empty (m, c, c) stack; got {mats.shape}")
    return _expm(np.mean([_logm(c) for c in mats], axis=0))


def inverse_sqrt(c: np.ndarray) -> np.ndarray:
    """``c^-1/2`` of an SPD matrix."""
    w, v = np.linalg.eigh(c)
    return (v / np.sqrt(np.clip(w, 1e-10, None))) @ v.T


def recentred_log_vectors(covs: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Whiten every window's matrices by its recording's mean, then take the log vector.

    Args:
        covs: ``(n, k, c, c)``: ``k`` matrices per window (full band, sub-bands, halves).
        groups: ``(n,)`` recording of each window.

    Returns:
        ``(n, k * c (c + 1) / 2)`` features.

    Raises:
        DataError: If the shapes disagree.
    """
    if covs.ndim != 4 or len(covs) != len(groups):
        raise DataError(f"covs must be (n, k, c, c) with one group per window; got {covs.shape}, {len(groups)}")
    n, k, c, _ = covs.shape
    out = np.empty((n, k * c * (c + 1) // 2))
    for g in np.unique(groups):
        m = np.flatnonzero(groups == g)
        refs = [inverse_sqrt(log_euclidean_mean(covs[m, j])) for j in range(k)]
        for i in m:
            out[i] = np.concatenate([spd_log_vector(refs[j] @ covs[i, j] @ refs[j]) for j in range(k)])
    return out
