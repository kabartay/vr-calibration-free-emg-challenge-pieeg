"""Named model presets: the only place where configurations are wired to classifiers.

Every run in docs/DESIGN.md maps to one preset name. Add a preset here, never a flag in the adapters.

Adapters are imported inside :meth:`Preset.build`: torch and LightGBM ship different OpenMP runtimes and
the process segfaults when both are loaded (measured 2026-11-24), so a process loads only the one it uses.

Contents:
    Preset: Base class of a named configuration.
    LgbmPreset, SklearnPreset, CnnPreset: The model families.
    PRESETS: Every preset by name.
    factory: A :data:`aura.application.ports.ClassifierFactory` for a preset and seed.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from typing import Any, Final

from aura.application.ports import Classifier, ClassifierFactory
from aura.domain.errors import ConfigError
from aura.domain.features import FeatureConfig


@dataclass(frozen=True)
class Preset(ABC):
    """A named configuration of one model family.

    Attributes:
        options: Keyword arguments of the family's config dataclass.
        description: One line for the docs.
    """

    options: dict[str, Any] = field(default_factory=dict)
    description: str = ""

    @abstractmethod
    def build(self, name: str, seed: int) -> Classifier:
        """Instantiate an unfitted classifier.

        Raises:
            ConfigError: If an option is not a field of the family's config.
        """


@dataclass(frozen=True)
class LgbmPreset(Preset):
    """LightGBM preset: ``options`` are fields of :class:`aura.adapters.lgbm.LgbmConfig`."""

    def build(self, name: str, seed: int) -> Classifier:
        """Instantiate the classifier with ``seed`` in the booster parameters."""
        from aura.adapters.lgbm import LgbmClassifier, LgbmConfig

        try:
            config = LgbmConfig(**self.options)
        except TypeError as error:
            raise ConfigError(f"preset {name}: {error}") from error
        config.params = {**config.params, "seed": seed}
        return LgbmClassifier(config, name)


@dataclass(frozen=True)
class CnnPreset(Preset):
    """CNN preset: ``options`` are fields of :class:`aura.adapters.cnn.CnnConfig`."""

    def build(self, name: str, seed: int) -> Classifier:
        """Instantiate the classifier with ``seed``."""
        from aura.adapters.cnn import CnnClassifier, CnnConfig

        try:
            config = replace(CnnConfig(**self.options), seed=seed)
        except TypeError as error:
            raise ConfigError(f"preset {name}: {error}") from error
        return CnnClassifier(config, name)


@dataclass(frozen=True)
class SklearnPreset(Preset):
    """scikit-learn preset: ``options`` are fields of :class:`aura.adapters.sklearn_models.SklearnConfig`."""

    def build(self, name: str, seed: int) -> Classifier:
        """Instantiate the classifier with ``seed``."""
        from aura.adapters.sklearn_models import SklearnClassifier, SklearnConfig

        try:
            config = SklearnConfig(**{**self.options, "seed": seed})
        except TypeError as error:
            raise ConfigError(f"preset {name}: {error}") from error
        return SklearnClassifier(config, name)


_BANDS = FeatureConfig(emg_cov=True, emg_cov_bands=True)
_LGBM_BASE: Final[dict[str, Any]] = {
    "objective": "multiclass",
    "num_class": 6,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "num_threads": 4,
    "verbose": -1,
    "seed": 0,
}
_FULL = FeatureConfig(emg_cov=True, emg_cov_bands=True, emg_eigen=True, exclude_mains=True)

PRESETS: Final[dict[str, Preset]] = {
    "lgbm": LgbmPreset(description="all default feature groups"),
    "lgbm-cov": LgbmPreset(
        {"features": FeatureConfig(emg_cov=True)}, "defaults + log-covariance of the EMG (current best)"
    ),
    "lgbm-cov2": LgbmPreset(
        {"features": FeatureConfig(emg_cov=True, emg_cov_low=True)}, "defaults + covariance of high and low band"
    ),
    "lgbm-noamp": LgbmPreset({"features": FeatureConfig(emg_amplitude=False)}, "without EMG amplitude features"),
    "lgbm-emg": LgbmPreset({"features": FeatureConfig(imu=False)}, "EMG groups only"),
    "lgbm-imu": LgbmPreset(
        {"features": FeatureConfig(emg_amplitude=False, emg_pattern=False, emg_time=False)}, "IMU only"
    ),
    "lgbm-groupz": LgbmPreset({"group_standardise": True}, "per-recording z-scored features (transductive)"),
    "lgbm-bands": LgbmPreset({"features": _BANDS}, "lgbm-cov + sub-band and half-window covariances"),
    "lgbm-nomains": LgbmPreset(
        {"features": FeatureConfig(emg_cov=True, exclude_mains=True)}, "lgbm-cov with 45-70 Hz left out of spectra"
    ),
    "lgbm-eigen": LgbmPreset({"features": FeatureConfig(emg_cov=True, emg_eigen=True)}, "lgbm-cov + eigen shares"),
    "lgbm-full": LgbmPreset({"features": _FULL}, "bands + eigen shares + mains-free spectra"),
    # 3-booster bags on the band features (steadier comparisons; DESIGN 5.11)
    "bag-bands": LgbmPreset({"features": _BANDS, "n_seeds": 3}, "lgbm-bands, 3 boosters averaged"),
    "bag-bands-reg": LgbmPreset(
        {
            "features": _BANDS,
            "n_seeds": 3,
            "rounds": 900,
            "params": {
                **_LGBM_BASE,
                "learning_rate": 0.02,
                "num_leaves": 7,
                "min_data_in_leaf": 40,
                "feature_fraction": 0.3,
                "lambda_l2": 5.0,
            },
        },
        "bag-bands with shallower, more regularised trees",
    ),
    "bag-bands-gain": LgbmPreset(
        {"features": _BANDS, "n_seeds": 3, "gain_copies": 2, "gain_jitter": 0.3},
        "bag-bands + 2 per-channel gain copies of each training window",
    ),
    "bag-bands-gain4": LgbmPreset(
        {"features": _BANDS, "n_seeds": 3, "gain_copies": 4, "gain_jitter": 0.3}, "bag-bands-gain with 4 copies"
    ),
    "bag-bands-gain05": LgbmPreset(
        {"features": _BANDS, "n_seeds": 3, "gain_copies": 2, "gain_jitter": 0.5}, "bag-bands-gain, log-gain sd 0.5"
    ),
    "bag5-gain6": LgbmPreset(
        {"features": _BANDS, "n_seeds": 5, "gain_copies": 6}, "bag-bands-gain4 with 5 boosters and 6 gain copies"
    ),
    "bag-gain4-noamp": LgbmPreset(
        {
            "features": FeatureConfig(emg_amplitude=False, emg_cov=True, emg_cov_bands=True),
            "n_seeds": 3,
            "gain_copies": 4,
        },
        "bag-bands-gain4 without the EMG amplitude group",
    ),
    "bag-gain4-noamp-notime": LgbmPreset(
        {
            "features": FeatureConfig(emg_amplitude=False, emg_time=False, emg_cov=True, emg_cov_bands=True),
            "n_seeds": 3,
            "gain_copies": 4,
        },
        "bag-gain4-noamp without the time-profile group",
    ),
    "bag-gain6-noamp": LgbmPreset(
        {
            "features": FeatureConfig(emg_amplitude=False, emg_cov=True, emg_cov_bands=True),
            "n_seeds": 3,
            "gain_copies": 6,
        },
        "bag-gain4-noamp with 6 gain copies",
    ),
    "bag-gain4-noamp-rc": LgbmPreset(
        {
            "features": FeatureConfig(emg_amplitude=False, emg_cov=True, emg_cov_bands=True),
            "n_seeds": 3,
            "gain_copies": 4,
            "recentre_cov": True,
        },
        "bag-gain4-noamp with covariances recentred per recording (per-file statistics; not live-capable)",
    ),
    "bag-gain4-noamp-aux": LgbmPreset(
        {
            "features": FeatureConfig(emg_amplitude=False, emg_cov=True, emg_cov_bands=True),
            "n_seeds": 3,
            "gain_copies": 4,
            "aux_stack": True,
        },
        "bag-gain4-noamp + predicted hand-tracking values (curls, pinch, openness, thumb-up) as features",
    ),
    "bag-gain4-noamp-rate": LgbmPreset(
        {
            "features": FeatureConfig(emg_amplitude=False, emg_cov=True, emg_cov_bands=True, own_rate=True),
            "n_seeds": 3,
            "gain_copies": 4,
        },
        "bag-gain4-noamp with frequency features at each window's own sampling rate",
    ),
    "bag-gain4-noamp-big": LgbmPreset(
        {
            "features": FeatureConfig(emg_amplitude=False, emg_cov=True, emg_cov_bands=True),
            "n_seeds": 3,
            "gain_copies": 4,
            "params": {
                **_LGBM_BASE,
                "learning_rate": 0.03,
                "num_leaves": 31,
                "min_data_in_leaf": 10,
                "feature_fraction": 0.7,
                "lambda_l2": 1.0,
            },
        },
        "bag-gain4-noamp with larger trees",
    ),
    "bag-gain4-noamp-ds2": LgbmPreset(
        {
            "features": FeatureConfig(emg_amplitude=False, emg_cov=True, emg_cov_bands=True),
            "n_seeds": 3,
            "gain_copies": 4,
            "drop_session_features": 0.2,
        },
        "bag-gain4-noamp without the 20% most session-dependent features",
    ),
    "bag-gain4-noamp-ds4": LgbmPreset(
        {
            "features": FeatureConfig(emg_amplitude=False, emg_cov=True, emg_cov_bands=True),
            "n_seeds": 3,
            "gain_copies": 4,
            "drop_session_features": 0.4,
        },
        "bag-gain4-noamp without the 40% most session-dependent features",
    ),
    "bag-gain4-noamp-tta4": LgbmPreset(
        {
            "features": FeatureConfig(emg_amplitude=False, emg_cov=True, emg_cov_bands=True),
            "n_seeds": 3,
            "gain_copies": 4,
            "tta_copies": 4,
        },
        "bag-gain4-noamp, predictions averaged over the window and 4 gain copies of it",
    ),
    "bag-gain4-noamp-fine": LgbmPreset(
        {
            "features": FeatureConfig(emg_amplitude=False, emg_cov=True, emg_cov_bands=True, emg_cov_fine=True),
            "n_seeds": 3,
            "gain_copies": 4,
        },
        "bag-gain4-noamp + log-covariances in 4 narrower bands (filter bank)",
    ),
    "bag-gain4-noamp-joint": LgbmPreset(
        {
            "features": FeatureConfig(emg_amplitude=False, emg_cov=True, emg_cov_bands=True, emg_imu_cov=True),
            "n_seeds": 3,
            "gain_copies": 4,
        },
        "bag-gain4-noamp + log-map of the EMG-envelope and IMU correlation matrix",
    ),
    "bag-gain4-r800": LgbmPreset(
        {"features": _BANDS, "n_seeds": 3, "gain_copies": 4, "rounds": 800}, "bag-bands-gain4 with 800 rounds"
    ),
    "bag-gain4-rot": LgbmPreset(
        {"features": _BANDS, "n_seeds": 3, "gain_copies": 4, "rotations": (-1, 1)},
        "bag-bands-gain4 + copies with the EMG channels rotated by -1 and +1",
    ),
    "bag-gain4-shape": LgbmPreset(
        {"features": FeatureConfig(emg_cov=True, emg_cov_bands=True, emg_shape=True), "n_seeds": 3, "gain_copies": 4},
        "bag-bands-gain4 + activity-shape features (pinch)",
    ),
    "et-cov": SklearnPreset(
        {"learner": "extra_trees", "features": FeatureConfig(emg_cov=True)}, "ExtraTrees, lgbm-cov features"
    ),
    "lr-cov": SklearnPreset(
        {"learner": "logistic", "features": FeatureConfig(emg_cov=True)}, "logistic regression, lgbm-cov features"
    ),
    "hgb-gain4-noamp": SklearnPreset(
        {
            "learner": "hist_gb",
            "features": FeatureConfig(emg_amplitude=False, emg_cov=True, emg_cov_bands=True),
            "gain_copies": 4,
        },
        "scikit-learn histogram gradient boosting on the bag-gain4-noamp features and gain copies (blend partner)",
    ),
    "cnn": CnnPreset(description="residual 1-D CNN, EMG + IMU"),
    "cnn-shift1": CnnPreset({"channel_shift": 1}, "CNN with random rotation of the EMG channels by one"),
    "cnn-emg": CnnPreset({"use_imu": False}, "CNN on EMG only"),
    "cnn-v2": CnnPreset(
        {
            "channel_shift": 1,
            "gain_jitter": 0.35,
            "time_warp": 0.15,
            "channel_dropout": 0.35,
            "noise": 0.05,
            "adversarial": 0.08,
            "epochs": 60,
        },
        "CNN with the notebooks' augmentation set, subject-adversarial head, 60 epochs",
    ),
}


def factory(name: str, seed: int = 0) -> ClassifierFactory:
    """A factory that builds preset ``name`` with ``seed``.

    Raises:
        ConfigError: If ``name`` is not a preset.
    """
    if name not in PRESETS:
        raise ConfigError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}")
    preset = PRESETS[name]

    def build() -> Classifier:
        return preset.build(name, seed)

    return build
