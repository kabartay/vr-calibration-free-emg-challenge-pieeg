"""Per-process cache of window features, shared by every feature-based classifier.

Contents:
    FeatureCache: Features of each window object per configuration (weak keys).
    SHARED_CACHE: The process-wide instance.
"""

from __future__ import annotations

import weakref

import numpy as np

from aura.domain.errors import DataError
from aura.domain.features import FeatureConfig, covariance_set, window_features
from aura.domain.windows import Window


class FeatureCache:
    """Features of each :class:`Window` per :class:`FeatureConfig`.

    Cross-validation hands the same window objects to every fold, so each window is featurised once
    per process instead of once per fold. Windows are weak keys (they hash by identity), so entries
    disappear with their windows.
    """

    def __init__(self) -> None:
        self._store: weakref.WeakKeyDictionary[Window, dict[FeatureConfig, np.ndarray]] = weakref.WeakKeyDictionary()
        self._covs: weakref.WeakKeyDictionary[Window, dict[FeatureConfig, np.ndarray]] = weakref.WeakKeyDictionary()

    def __len__(self) -> int:
        return len(self._store)

    def matrix(self, windows: list[Window], config: FeatureConfig) -> np.ndarray:
        """``(len(windows), n_features)`` features.

        Raises:
            DataError: If ``windows`` is empty.
        """
        if not windows:
            raise DataError("cannot featurise zero windows")
        rows = []
        for w in windows:
            per_config = self._store.setdefault(w, {})
            row = per_config.get(config)
            if row is None:
                row = per_config[config] = window_features(w, config)
            rows.append(row)
        return np.stack(rows)

    def covariances(self, windows: list[Window], config: FeatureConfig) -> np.ndarray:
        """``(len(windows), k, 8, 8)`` covariance matrices (:func:`covariance_set`), cached like features."""
        if not windows:
            raise DataError("cannot compute covariances of zero windows")
        rows = []
        for w in windows:
            per_config = self._covs.setdefault(w, {})
            mats = per_config.get(config)
            if mats is None:
                mats = per_config[config] = covariance_set(w, config)
            rows.append(mats)
        return np.stack(rows)


SHARED_CACHE = FeatureCache()
"""Process-wide cache used by default, so every fold's fresh classifier reuses earlier features."""
