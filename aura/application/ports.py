"""Ports: what the use cases need from the outside world, as structural protocols.

Adapters implement these without inheriting from them; the use cases depend only on the protocols, so
a new model or data source never touches the application layer.

Contents:
    WindowSource: Training crops and test actions.
    Classifier, ClassifierFactory: A gesture model and a builder of fresh ones.
    SubmissionSink: Where predictions go.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol, runtime_checkable

import numpy as np

from aura.domain.windows import CropPlan, WindowSet


@runtime_checkable
class WindowSource(Protocol):
    """Supplies training crops and test actions."""

    def train(self, plan: CropPlan) -> WindowSet:
        """Training windows cut from every guided segment by ``plan``, labelled, grouped by session."""
        ...

    def test(self) -> WindowSet:
        """The test actions in ``sample_submission.csv`` order, grouped by test file."""
        ...


@runtime_checkable
class Classifier(Protocol):
    """A gesture model. Each instance is fitted once; the use cases build a fresh one per fold.

    Attributes:
        name: Preset name, used in logs and run metadata.
    """

    name: str

    def fit(self, train: WindowSet) -> None:
        """Fit on labelled windows. ``train.groups`` may be used for normalisation, never as a feature.

        Raises:
            DataError: If ``train`` is unlabelled or empty.
        """
        ...

    def predict_proba(self, windows: WindowSet) -> np.ndarray:
        """``(len(windows), 6)`` class probabilities, columns in :data:`aura.domain.labels.GESTURES` order.

        Raises:
            NotFittedError: If called before :meth:`fit`.
        """
        ...


ClassifierFactory = Callable[[], Classifier]
"""Builds an unfitted classifier."""


@runtime_checkable
class SubmissionSink(Protocol):
    """Writes predictions in the Kaggle format."""

    def write(self, ids: list[str], gestures: list[str]) -> None:
        """Write one row per id, in the given order.

        Raises:
            DataError: If ids repeat, labels are unknown or the lengths differ.
        """
        ...
