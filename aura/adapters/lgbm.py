"""LightGBM on the hand-crafted window features."""

from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np

from aura.domain.features import FeatureConfig, standardise_within_groups, window_features
from aura.domain.labels import GESTURES
from aura.domain.windows import Window, WindowSet

# Features of each window object, per configuration. Cross-validation passes the same Window objects to
# every fold, so each window is featurised once per process. The window is kept in the value so its id
# cannot be reused while the entry lives.
_CACHE: dict[tuple[int, FeatureConfig], tuple[Window, np.ndarray]] = {}


def cached_features(windows: list[Window], config: FeatureConfig) -> np.ndarray:
    """``(len(windows), n_features)`` features, computed once per window object and configuration."""
    rows = []
    for w in windows:
        key = (id(w), config)
        hit = _CACHE.get(key)
        if hit is None or hit[0] is not w:
            hit = (w, window_features(w, config))
            _CACHE[key] = hit
        rows.append(hit[1])
    return np.stack(rows)


@dataclass
class LgbmConfig:
    """Booster and preprocessing settings.

    Attributes:
        features: Feature groups.
        group_standardise: Z-score features within each session / test file (whole-recording
            statistics; an experiment arm, see :func:`standardise_within_groups`).
        balanced: Weight classes inversely to their frequency, so the arg-max suits macro F1.
        params: LightGBM parameters.
        rounds: Boosting rounds.
    """

    features: FeatureConfig = field(default_factory=FeatureConfig)
    group_standardise: bool = False
    balanced: bool = True
    params: dict = field(
        default_factory=lambda: {
            "objective": "multiclass",
            "num_class": len(GESTURES),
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
    )
    rounds: int = 400


class LgbmClassifier:
    """:class:`aura.application.ports.Classifier` with LightGBM over :mod:`aura.domain.features`."""

    def __init__(self, config: LgbmConfig | None = None, name: str = "lgbm") -> None:
        self.config = config or LgbmConfig()
        self.name = name
        self.booster: lgb.Booster | None = None

    def _matrix(self, windows: WindowSet) -> np.ndarray:
        x = cached_features(windows.windows, self.config.features)
        return standardise_within_groups(x, windows.groups) if self.config.group_standardise else x

    def fit(self, train: WindowSet) -> None:
        """Train the booster on ``train`` (labels required)."""
        assert train.labels is not None
        x = self._matrix(train)
        y = train.labels
        weight = None
        if self.config.balanced:
            counts = np.bincount(y, minlength=len(GESTURES)).astype(float)
            weight = (len(y) / (len(GESTURES) * np.maximum(counts, 1)))[y]
        data = lgb.Dataset(x, label=y, weight=weight)
        self.booster = lgb.train(self.config.params, data, num_boost_round=self.config.rounds)

    def predict_proba(self, windows: WindowSet) -> np.ndarray:
        """Class probabilities, ``(n, 6)``."""
        assert self.booster is not None, "fit first"
        return np.asarray(self.booster.predict(self._matrix(windows)))
