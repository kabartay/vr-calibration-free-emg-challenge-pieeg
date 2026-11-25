"""The competition metric and the paired bootstrap used to adopt changes.

Contents:
    confusion, per_class_f1, macro_f1: Macro F1 over the six gestures (the Evaluation page).
    PairedComparison, paired_bootstrap: Candidate-minus-baseline gain, resampled over sessions, and
        the adoption rule.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aura.domain.errors import DataError
from aura.domain.labels import N_CLASSES


def _check_pair(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> None:
    if y_true.shape != y_pred.shape or y_true.ndim != 1:
        raise DataError(f"y_true and y_pred must be 1-D of equal length; got {y_true.shape}, {y_pred.shape}")
    for name, y in (("y_true", y_true), ("y_pred", y_pred)):
        if y.size and (y.min() < 0 or y.max() >= n_classes):
            raise DataError(f"{name} codes must lie in [0, {n_classes})")


def confusion(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = N_CLASSES) -> np.ndarray:
    """Confusion counts, rows = truth, columns = prediction.

    Raises:
        DataError: If the vectors differ in shape or hold codes outside ``range(n_classes)``.
    """
    _check_pair(y_true, y_pred, n_classes)
    m = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(m, (y_true, y_pred), 1)
    return m


def per_class_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = N_CLASSES) -> np.ndarray:
    """F1 of each class; a class absent from both truth and prediction scores 0, as in scikit-learn."""
    m = confusion(y_true, y_pred, n_classes)
    tp = np.diag(m).astype(float)
    denom = m.sum(axis=0) + m.sum(axis=1)
    return np.divide(2 * tp, denom, out=np.zeros(n_classes), where=denom > 0)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = N_CLASSES) -> float:
    """Unweighted mean of the per-class F1 scores (Evaluation page).

    Averages over all six classes, so a class never predicted and never present still counts as 0;
    every test session holds all six, so this matches the leaderboard.
    """
    return float(per_class_f1(y_true, y_pred, n_classes).mean())


@dataclass(frozen=True)
class PairedComparison:
    """Paired bootstrap of ``candidate - baseline`` macro F1.

    Attributes:
        gain: Observed difference on the full set.
        low: 2.5th percentile of the resampled differences.
        high: 97.5th percentile.
        group_gains: Difference per validation group (session), in group order.
    """

    gain: float
    low: float
    high: float
    group_gains: np.ndarray

    @property
    def adopt(self) -> bool:
        """Adoption rule: the 95% interval lies above zero and more groups gain than lose.

        A session has 6 windows per gesture, so one flipped window moves its macro F1 by about 0.05; a
        stricter per-session rule (at most a quarter losing) rejected even clear gains (DESIGN 2026-11-24).
        """
        return self.low > 0 and int((self.group_gains > 0).sum()) > int((self.group_gains < 0).sum())


def paired_bootstrap(
    y_true: np.ndarray,
    pred_base: np.ndarray,
    pred_new: np.ndarray,
    groups: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 0,
) -> PairedComparison:
    """Compare two prediction vectors on the same windows by resampling whole groups.

    Groups (sessions) are resampled rather than windows, since windows of one session share a person
    and a device placement and are not independent.

    Args:
        y_true: True codes.
        pred_base: Baseline predicted codes.
        pred_new: Candidate predicted codes.
        groups: Session of each window.
        n_resamples: Bootstrap resamples.
        seed: Resampling seed.

    Returns:
        The observed gain, its 95% interval and the gain per group.

    Raises:
        DataError: If the inputs differ in length or ``n_resamples`` is not positive.
    """
    if not (len(y_true) == len(pred_base) == len(pred_new) == len(groups)):
        raise DataError("paired_bootstrap needs equal-length truth, predictions and groups")
    if n_resamples < 1:
        raise DataError(f"n_resamples must be positive; got {n_resamples}")
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in uniq]
    gains = np.empty(n_resamples)
    for r in range(n_resamples):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))])
        gains[r] = macro_f1(y_true[idx], pred_new[idx]) - macro_f1(y_true[idx], pred_base[idx])
    per_group = np.array([macro_f1(y_true[m], pred_new[m]) - macro_f1(y_true[m], pred_base[m]) for m in members])
    return PairedComparison(
        gain=macro_f1(y_true, pred_new) - macro_f1(y_true, pred_base),
        low=float(np.quantile(gains, 0.025)),
        high=float(np.quantile(gains, 0.975)),
        group_gains=per_group,
    )
