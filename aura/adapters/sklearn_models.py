"""scikit-learn classifiers on the hand-crafted window features, for ensemble diversity.

Public notebooks blend tree ensembles, linear models and other gradient-boosting libraries with LightGBM
(DESIGN 5.10). These adapters reuse the LightGBM feature pipeline, :class:`FeatureCache` and the gain
augmentation, so a blend differs only in the learner.

Contents:
    SklearnConfig: Learner choice and feature groups.
    SklearnClassifier: The :class:`aura.application.ports.Classifier`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final, Literal

import numpy as np
from sklearn.base import ClassifierMixin
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from aura.adapters.feature_cache import SHARED_CACHE, FeatureCache
from aura.domain.errors import ConfigError, NotFittedError
from aura.domain.features import FeatureConfig
from aura.domain.labels import N_CLASSES
from aura.domain.windows import WindowSet

Learner = Literal["extra_trees", "logistic", "hist_gb"]
_LEARNERS: Final[tuple[str, ...]] = ("extra_trees", "logistic", "hist_gb")


@dataclass
class SklearnConfig:
    """Learner and features.

    Attributes:
        learner: ``extra_trees`` (900 trees, balanced subsample), ``logistic`` (standardised, L2) or
            ``hist_gb`` (scikit-learn's histogram gradient boosting, settings close to the LightGBM preset).
        features: Feature groups.
        c: Inverse L2 strength of the logistic model.
        seed: Random seed.
        n_jobs: Threads (the machine is shared).
        gain_copies: Extra per-channel EMG gain copies of every training window (as in LightGBM).
        gain_jitter: Standard deviation of the log gain.
    """

    learner: Learner = "extra_trees"
    features: FeatureConfig = field(default_factory=FeatureConfig)
    c: float = 0.05
    seed: int = 0
    n_jobs: int = 4
    gain_copies: int = 0
    gain_jitter: float = 0.3

    def __post_init__(self) -> None:
        if self.learner not in _LEARNERS:
            raise ConfigError(f"learner must be one of {_LEARNERS}; got {self.learner!r}")
        if self.c <= 0:
            raise ConfigError(f"c must be positive; got {self.c}")
        if self.gain_copies < 0 or self.gain_jitter < 0:
            raise ConfigError(f"gain_copies and gain_jitter must be >= 0; got {self.gain_copies}, {self.gain_jitter}")


class SklearnClassifier:
    """:class:`aura.application.ports.Classifier` wrapping one scikit-learn learner.

    Args:
        config: Settings.
        name: Preset name.
        cache: Feature cache; defaults to the process-wide one.
    """

    def __init__(
        self, config: SklearnConfig | None = None, name: str = "et", cache: FeatureCache | None = None
    ) -> None:
        self.config = config or SklearnConfig()
        self.name = name
        self.cache = cache or SHARED_CACHE
        self.model: ClassifierMixin | None = None

    def __repr__(self) -> str:
        return f"SklearnClassifier(name={self.name!r}, learner={self.config.learner}, fitted={self.model is not None})"

    def _build(self) -> ClassifierMixin:
        cfg = self.config
        if cfg.learner == "extra_trees":
            return ExtraTreesClassifier(
                n_estimators=900,
                max_features="sqrt",
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                n_jobs=cfg.n_jobs,
                random_state=cfg.seed,
            )
        if cfg.learner == "hist_gb":
            return HistGradientBoostingClassifier(
                learning_rate=0.05,
                max_iter=400,
                max_leaf_nodes=15,
                min_samples_leaf=20,
                l2_regularization=1.0,
                max_features=0.5,
                class_weight="balanced",
                early_stopping=False,
                random_state=cfg.seed,
            )
        return make_pipeline(
            StandardScaler(), LogisticRegression(C=cfg.c, class_weight="balanced", max_iter=5000, random_state=cfg.seed)
        )

    def fit(self, train: WindowSet) -> None:
        """Fit the learner on ``train``.

        Raises:
            DataError: If ``train`` is unlabelled or empty.
        """
        if self.config.gain_copies:
            from aura.adapters.lgbm import GainAugmenter  # numpy-only class; LightGBM and sklearn coexist

            train = GainAugmenter(self.config.gain_copies, self.config.gain_jitter).augment(train)
        y = train.require_labels()
        x = self.cache.matrix(train.windows, self.config.features)
        self.model = self._build()
        with threadpool_limits(self.config.n_jobs):
            self.model.fit(np.nan_to_num(x), y)

    def predict_proba(self, windows: WindowSet) -> np.ndarray:
        """Class probabilities, ``(n, 6)``, columns in gesture order even if a class was absent in training.

        Raises:
            NotFittedError: If called before :meth:`fit`.
        """
        if self.model is None:
            raise NotFittedError(f"{self.name}: call fit() before predict_proba()")
        x = np.nan_to_num(self.cache.matrix(windows.windows, self.config.features))
        probs = np.zeros((len(x), N_CLASSES))
        with threadpool_limits(self.config.n_jobs):
            probs[:, self.model.classes_] = self.model.predict_proba(x)
        return probs
