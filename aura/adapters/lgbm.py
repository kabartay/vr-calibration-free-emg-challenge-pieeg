"""LightGBM on the hand-crafted window features.

Contents:
    FeatureCache: Features of each window object, computed once per process and configuration.
    LgbmConfig: Booster and preprocessing settings.
    LgbmClassifier: The :class:`aura.application.ports.Classifier`.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass, field
from typing import Any

import lightgbm as lgb
import numpy as np

from aura.domain.errors import ConfigError, DataError, NotFittedError
from aura.domain.features import FeatureConfig, standardise_within_groups, window_features
from aura.domain.labels import N_CLASSES
from aura.domain.windows import Window, WindowSet


class FeatureCache:
    """Features of each :class:`Window` per :class:`FeatureConfig`.

    Cross-validation hands the same window objects to every fold, so each window is featurised once
    per process instead of once per fold. Windows are weak keys (they hash by identity), so entries
    disappear with their windows.
    """

    def __init__(self) -> None:
        self._store: weakref.WeakKeyDictionary[Window, dict[FeatureConfig, np.ndarray]] = weakref.WeakKeyDictionary()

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


SHARED_CACHE = FeatureCache()
"""Process-wide cache used by default, so every fold's fresh classifier reuses earlier features."""


def _default_params() -> dict[str, Any]:
    return {
        "objective": "multiclass",
        "num_class": N_CLASSES,
        "learning_rate": 0.03,
        "num_leaves": 15,
        "min_data_in_leaf": 20,
        "feature_fraction": 0.5,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "num_threads": 4,
        "verbose": -1,
        "seed": 0,
    }


@dataclass
class LgbmConfig:
    """Booster and preprocessing settings.

    Attributes:
        features: Feature groups.
        group_standardise: Z-score features within each session / test file (whole-recording
            statistics; an experiment arm, see :func:`standardise_within_groups`).
        balanced: Weight classes inversely to their frequency, so the arg-max suits macro F1.
        params: LightGBM parameters (``num_threads`` 4: the machine is shared).
        rounds: Boosting rounds.

    Raises:
        ConfigError: If ``rounds`` is not positive.
    """

    features: FeatureConfig = field(default_factory=FeatureConfig)
    group_standardise: bool = False
    balanced: bool = True
    params: dict[str, Any] = field(default_factory=_default_params)
    rounds: int = 400

    def __post_init__(self) -> None:
        if self.rounds < 1:
            raise ConfigError(f"rounds must be positive; got {self.rounds}")


class LgbmClassifier:
    """:class:`aura.application.ports.Classifier` with LightGBM over :mod:`aura.domain.features`.

    Args:
        config: Settings; defaults to :class:`LgbmConfig`.
        name: Preset name.
        cache: Feature cache; defaults to the process-wide :data:`SHARED_CACHE`.
    """

    def __init__(self, config: LgbmConfig | None = None, name: str = "lgbm", cache: FeatureCache | None = None) -> None:
        self.config = config or LgbmConfig()
        self.name = name
        self.cache = cache or SHARED_CACHE
        self.booster: lgb.Booster | None = None

    def __repr__(self) -> str:
        return f"LgbmClassifier(name={self.name!r}, fitted={self.booster is not None})"

    def _matrix(self, windows: WindowSet) -> np.ndarray:
        x = self.cache.matrix(windows.windows, self.config.features)
        return standardise_within_groups(x, windows.groups) if self.config.group_standardise else x

    def fit(self, train: WindowSet) -> None:
        """Train the booster on ``train``.

        Raises:
            DataError: If ``train`` is unlabelled or empty.
        """
        y = train.require_labels()
        x = self._matrix(train)
        weight = None
        if self.config.balanced:
            counts = np.bincount(y, minlength=N_CLASSES).astype(float)
            weight = (len(y) / (N_CLASSES * np.maximum(counts, 1)))[y]
        data = lgb.Dataset(x, label=y, weight=weight)
        self.booster = lgb.train(self.config.params, data, num_boost_round=self.config.rounds)

    def predict_proba(self, windows: WindowSet) -> np.ndarray:
        """Class probabilities, ``(n, 6)``.

        Raises:
            NotFittedError: If called before :meth:`fit`.
        """
        if self.booster is None:
            raise NotFittedError(f"{self.name}: call fit() before predict_proba()")
        return np.asarray(self.booster.predict(self._matrix(windows)))
