"""Session-disjoint cross-validation and the final fit-and-predict."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from aura.application.ports import ClassifierFactory, SubmissionSink
from aura.domain.folds import fold_of
from aura.domain.labels import GESTURES, decode
from aura.domain.metric import macro_f1, per_class_f1
from aura.domain.windows import WindowSet


@dataclass
class CrossValidation:
    """Out-of-fold predictions on the evaluation windows.

    Attributes:
        probs: ``(n, 6)`` out-of-fold probabilities, aligned with the evaluation set.
        labels: True codes.
        groups: Session of each evaluation window.
        folds: Fold of each evaluation window.
        seconds: Wall time per fold.
    """

    probs: np.ndarray
    labels: np.ndarray
    groups: np.ndarray
    folds: np.ndarray
    seconds: list[float] = field(default_factory=list)

    @property
    def predictions(self) -> np.ndarray:
        """Arg-max codes."""
        return self.probs.argmax(axis=1)

    def score(self) -> float:
        """Macro F1 over all evaluation windows."""
        return macro_f1(self.labels, self.predictions)

    def fold_scores(self) -> list[float]:
        """Macro F1 of each fold."""
        return [
            macro_f1(self.labels[self.folds == k], self.predictions[self.folds == k]) for k in np.unique(self.folds)
        ]

    def session_scores(self) -> dict[int, float]:
        """Macro F1 of each held-out session (one person, one device placement)."""
        p = self.predictions
        return {int(g): macro_f1(self.labels[self.groups == g], p[self.groups == g]) for g in np.unique(self.groups)}

    def class_f1(self) -> dict[str, float]:
        """F1 of each gesture over all evaluation windows."""
        return dict(zip(GESTURES, per_class_f1(self.labels, self.predictions).round(4).tolist(), strict=True))


def cross_validate(
    factory: ClassifierFactory,
    train: WindowSet,
    evaluation: WindowSet,
    folds: list[int] | None = None,
) -> CrossValidation:
    """Fit on the training crops of the other sessions, predict each fold's evaluation windows.

    Args:
        factory: Builds a fresh classifier per fold.
        train: Labelled training crops (possibly several per segment).
        evaluation: One test-like window per segment, labelled; its sessions decide the folds.
        folds: Restrict to these fold indices (for quick looks); ``None`` runs all.

    Returns:
        Out-of-fold predictions; windows of folds not run keep zero probabilities.
    """
    assert train.labels is not None and evaluation.labels is not None
    train_fold = fold_of(train.groups)
    eval_fold = fold_of(evaluation.groups)
    probs = np.zeros((len(evaluation), len(GESTURES)))
    seconds = []
    for k in sorted(set(eval_fold.tolist()) if folds is None else folds):
        start = time.time()
        model = factory()
        model.fit(train.subset(train_fold != k))
        held = eval_fold == k
        probs[held] = model.predict_proba(evaluation.subset(held))
        seconds.append(time.time() - start)
    return CrossValidation(probs, evaluation.labels, evaluation.groups, eval_fold, seconds)


def fit_and_predict(factory: ClassifierFactory, train: WindowSet, test: WindowSet) -> np.ndarray:
    """Fit one classifier on all training crops and return test probabilities."""
    model = factory()
    model.fit(train)
    return model.predict_proba(test)


def write_submission(sink: SubmissionSink, test: WindowSet, codes: np.ndarray) -> list[str]:
    """Write one gesture per test window from class codes; returns the gestures written."""
    gestures = decode(codes)
    sink.write(test.ids, gestures)
    return gestures
