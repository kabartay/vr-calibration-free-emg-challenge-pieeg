"""The competition metric (macro F1 over the six gestures) and the paired bootstrap used to adopt changes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aura.domain.labels import GESTURES


def confusion(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = len(GESTURES)) -> np.ndarray:
    """Confusion counts, rows = truth, columns = prediction."""
    m = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(m, (y_true, y_pred), 1)
    return m


def per_class_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = len(GESTURES)) -> np.ndarray:
    """F1 of each class; a class absent from both truth and prediction scores 0, as in scikit-learn."""
    m = confusion(y_true, y_pred, n_classes)
    tp = np.diag(m).astype(float)
    denom = m.sum(axis=0) + m.sum(axis=1)
    return np.divide(2 * tp, denom, out=np.zeros(n_classes), where=denom > 0)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = len(GESTURES)) -> float:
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
    """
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
