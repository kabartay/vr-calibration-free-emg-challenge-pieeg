"""What the use cases need from the outside world, as protocols."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np

from aura.domain.windows import CropPlan, WindowSet


class WindowSource(Protocol):
    """Supplies training crops and test actions."""

    def train(self, plan: CropPlan) -> WindowSet:
        """Training windows cut from every guided segment by ``plan``, labelled, grouped by session."""
        ...

    def test(self) -> WindowSet:
        """The test actions in ``sample_submission.csv`` order, grouped by test file."""
        ...


class Classifier(Protocol):
    """A gesture model. One instance is fitted once; the use cases build a fresh one per fold."""

    name: str

    def fit(self, train: WindowSet) -> None:
        """Fit on labelled windows. ``train.groups`` may be used for normalisation, never as a feature."""
        ...

    def predict_proba(self, windows: WindowSet) -> np.ndarray:
        """``(len(windows), 6)`` class probabilities, columns in :data:`aura.domain.labels.GESTURES` order."""
        ...


ClassifierFactory = Callable[[], Classifier]
"""Builds an unfitted classifier."""


class SubmissionSink(Protocol):
    """Writes predictions in the Kaggle format."""

    def write(self, ids: list[str], gestures: list[str]) -> None:
        """Write one row per id, in the given order."""
        ...
