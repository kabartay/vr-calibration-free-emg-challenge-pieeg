"""Use case: classify one live window, as the host's verification on the Aura device will do.

The host's plan (FAQ 2026-11-13): each 1.4 s window is classified on its own, with no warm-up or
calibration. :class:`GesturePredictor` takes the raw arrays of one window, applies exactly the
test-file preprocessing (per-channel mean removal) and returns the gesture and its probabilities. It
keeps no state between calls.

Contents:
    Prediction: The result for one window.
    GesturePredictor: Raw window in, gesture out.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aura.application.ports import Classifier
from aura.domain.labels import GESTURES
from aura.domain.windows import Window, WindowSet, centred

NOMINAL_ROWS_PER_SECOND = 225.0
"""Used to build time stamps when the caller has none (the models do not use ``t``)."""


@dataclass(frozen=True)
class Prediction:
    """Gesture of one window.

    Attributes:
        gesture: The most probable gesture.
        probabilities: Probability per gesture, in :data:`aura.domain.labels.GESTURES` order.
    """

    gesture: str
    probabilities: dict[str, float]


class GesturePredictor:
    """Stateless single-window classifier around a fitted :class:`Classifier`.

    Args:
        classifier: A fitted model (for example :meth:`aura.adapters.lgbm.LgbmClassifier.load`).
    """

    def __init__(self, classifier: Classifier) -> None:
        self.classifier = classifier

    def predict(self, emg: np.ndarray, imu: np.ndarray, t: np.ndarray | None = None) -> Prediction:
        """Classify one window.

        Args:
            emg: ``(n, 8)`` raw EMG of the window (any offset; it is removed here).
            imu: ``(n, 6)`` accelerometer and gyroscope (``ax, ay, az, gx, gy, gz``).
            t: ``(n,)`` seconds; optional.

        Returns:
            The gesture and its probabilities.

        Raises:
            DataError: If the arrays have the wrong shapes.
        """
        emg = np.asarray(emg, dtype=np.float64)
        imu = np.asarray(imu, dtype=np.float64)
        times = np.arange(len(emg)) / NOMINAL_ROWS_PER_SECOND if t is None else np.asarray(t, dtype=np.float64)
        window = centred(Window(emg, imu, times))
        probs = self.classifier.predict_proba(WindowSet([window], ["live"], np.zeros(1, dtype=np.int64)))[0]
        return Prediction(GESTURES[int(np.argmax(probs))], dict(zip(GESTURES, probs.round(6).tolist(), strict=True)))
