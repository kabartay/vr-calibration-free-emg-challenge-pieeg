"""Named model presets: the only place where configurations are wired to classifiers.

Every preset is a factory; :func:`aura.application.crossval.cross_validate` builds a fresh model per fold.
Add a preset here, never a flag in the adapters, so every run in docs/DESIGN.md maps to one name.

Adapters are imported inside the factories: torch and LightGBM ship different OpenMP runtimes and the
process segfaults when both are loaded (measured 2026-11-24), so one process loads only one of them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from aura.application.ports import Classifier, ClassifierFactory
from aura.domain.features import FeatureConfig


@dataclass(frozen=True)
class LgbmPreset:
    """LightGBM preset: keyword arguments of :class:`aura.adapters.lgbm.LgbmConfig`."""

    options: dict[str, Any] = field(default_factory=dict)

    def build(self, name: str, seed: int) -> Classifier:
        """Instantiate the classifier."""
        from aura.adapters.lgbm import LgbmClassifier, LgbmConfig

        config = LgbmConfig(**self.options)
        config.params = {**config.params, "seed": seed}
        return LgbmClassifier(config, name)


@dataclass(frozen=True)
class CnnPreset:
    """CNN preset: keyword arguments of :class:`aura.adapters.cnn.CnnConfig`."""

    options: dict[str, Any] = field(default_factory=dict)

    def build(self, name: str, seed: int) -> Classifier:
        """Instantiate the classifier."""
        from aura.adapters.cnn import CnnClassifier, CnnConfig

        return CnnClassifier(CnnConfig(**{**self.options, "seed": seed}), name)


_NO_AMPLITUDE = FeatureConfig(emg_amplitude=False)
_EMG_ONLY = FeatureConfig(imu=False)
_IMU_ONLY = FeatureConfig(emg_amplitude=False, emg_pattern=False, emg_time=False)

PRESETS: dict[str, LgbmPreset | CnnPreset] = {
    # LightGBM on hand-crafted features
    "lgbm": LgbmPreset(),
    "lgbm-noamp": LgbmPreset({"features": _NO_AMPLITUDE}),
    "lgbm-emg": LgbmPreset({"features": _EMG_ONLY}),
    "lgbm-imu": LgbmPreset({"features": _IMU_ONLY}),
    # whole-recording standardisation (needs disclosure; see docs/DESIGN.md before adopting)
    "lgbm-groupz": LgbmPreset({"group_standardise": True}),
    "lgbm-cov": LgbmPreset({"features": FeatureConfig(emg_cov=True)}),
    "lgbm-cov2": LgbmPreset({"features": FeatureConfig(emg_cov=True, emg_cov_low=True)}),
    # 1-D CNN on the raw window
    "cnn": CnnPreset(),
    "cnn-shift1": CnnPreset({"channel_shift": 1}),
    "cnn-emg": CnnPreset({"use_imu": False}),
}


def factory(name: str, seed: int = 0) -> ClassifierFactory:
    """A factory building preset ``name`` with ``seed``."""
    preset = PRESETS[name]
    build: Callable[[], Classifier] = lambda: preset.build(name, seed)  # noqa: E731
    return build
