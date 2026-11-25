"""Use cases: session-disjoint cross-validation, the final fit-and-predict, and writing a submission.

Contents:
    CrossValidation: Out-of-fold probabilities with per-fold, per-session and per-class scores.
    cross_validate: Fit on the other sessions' crops, predict each fold's evaluation windows.
    fit_and_predict: One model on every session, probabilities for the test set.
    write_submission: Class codes to gesture names, through a :class:`SubmissionSink`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from aura.application.ports import ClassifierFactory, SubmissionSink
from aura.domain.errors import ConfigError, DataError
from aura.domain.folds import fold_of
from aura.domain.labels import GESTURES, N_CLASSES, decode
from aura.domain.metric import macro_f1, per_class_f1
from aura.domain.windows import WindowSet


@dataclass
class CrossValidation:
    """Out-of-fold predictions on the evaluation windows.

    Attributes:
        probs: ``(n, 6)`` out-of-fold probabilities, aligned with the evaluation set; rows of folds
            that were not run stay zero.
        labels: True codes.
        groups: Session of each evaluation window.
        folds: Fold of each evaluation window.
        ran: Mask of the windows whose fold was run.
        seconds: Wall time per fold run.
    """

    probs: np.ndarray
    labels: np.ndarray
    groups: np.ndarray
    folds: np.ndarray
    ran: np.ndarray
    seconds: list[float] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        """Whether every fold was run (only then is the run a valid OOF record)."""
        return bool(self.ran.all())

    @property
    def predictions(self) -> np.ndarray:
        """Arg-max codes of every window."""
        return self.probs.argmax(axis=1)

    def score(self) -> float:
        """Macro F1 over the windows whose fold was run."""
        return macro_f1(self.labels[self.ran], self.predictions[self.ran])

    def fold_scores(self) -> dict[int, float]:
        """Macro F1 of each fold that was run."""
        p = self.predictions
        return {
            int(k): macro_f1(self.labels[self.folds == k], p[self.folds == k]) for k in np.unique(self.folds[self.ran])
        }

    def session_scores(self) -> dict[int, float]:
        """Macro F1 of each held-out session that was run (one person, one device placement)."""
        p = self.predictions
        return {
            int(g): macro_f1(self.labels[self.groups == g], p[self.groups == g])
            for g in np.unique(self.groups[self.ran])
        }

    def class_f1(self) -> dict[str, float]:
        """F1 of each gesture over the windows whose fold was run."""
        f1 = per_class_f1(self.labels[self.ran], self.predictions[self.ran])
        return dict(zip(GESTURES, f1.round(4).tolist(), strict=True))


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
        Out-of-fold predictions.

    Raises:
        DataError: If either set is unlabelled.
        ConfigError: If ``folds`` names a fold that does not exist.
    """
    train.require_labels()
    labels = evaluation.require_labels()
    train_fold = fold_of(train.groups)
    eval_fold = fold_of(evaluation.groups)
    available = sorted(set(eval_fold.tolist()))
    chosen = available if folds is None else sorted(set(folds))
    missing = set(chosen) - set(available)
    if missing:
        raise ConfigError(f"folds {sorted(missing)} do not exist; available {available}")
    probs = np.zeros((len(evaluation), N_CLASSES))
    seconds = []
    for k in chosen:
        start = time.perf_counter()
        model = factory()
        model.fit(train.subset(train_fold != k))
        held = eval_fold == k
        probs[held] = model.predict_proba(evaluation.subset(held))
        seconds.append(time.perf_counter() - start)
    ran = np.isin(eval_fold, chosen)
    return CrossValidation(probs, labels, evaluation.groups, eval_fold, ran, seconds)


def fit_and_predict(factory: ClassifierFactory, train: WindowSet, test: WindowSet) -> np.ndarray:
    """Fit one classifier on all training crops and return test probabilities.

    Raises:
        DataError: If the training set is unlabelled or the model returns a wrongly shaped matrix.
    """
    train.require_labels()
    model = factory()
    model.fit(train)
    probs = model.predict_proba(test)
    if probs.shape != (len(test), N_CLASSES):
        raise DataError(f"{model.name} returned {probs.shape}; expected ({len(test)}, {N_CLASSES})")
    return probs


def write_submission(sink: SubmissionSink, test: WindowSet, codes: np.ndarray) -> list[str]:
    """Write one gesture per test window from class codes; returns the gestures written.

    Raises:
        DataError: If there is not exactly one code per test window.
    """
    if len(codes) != len(test):
        raise DataError(f"{len(codes)} predictions for {len(test)} test windows")
    gestures = decode(codes)
    sink.write(test.ids, gestures)
    return gestures
