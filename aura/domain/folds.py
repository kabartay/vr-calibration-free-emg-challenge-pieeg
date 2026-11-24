"""Session-disjoint folds.

The files carry no participant identifier, so the session (one training file) is the validation
group. If one person recorded several sessions, session-disjoint folds still leak that person and
overstate cross-person accuracy; docs/DATA.md records what is known about this.
"""

from __future__ import annotations

import numpy as np

N_FOLDS: int = 7
"""Folds over the 28 training sessions: four held-out sessions each."""

FOLD_SEED: int = 20261124
"""Fixed for the life of the competition so every run uses the same folds."""


def session_folds(sessions: np.ndarray, n_folds: int = N_FOLDS, seed: int = FOLD_SEED) -> dict[int, int]:
    """Assign each session to a fold by a seeded permutation.

    Args:
        sessions: Session numbers (any order, duplicates allowed).
        n_folds: Number of folds.
        seed: Permutation seed.

    Returns:
        Mapping from session number to fold index.
    """
    uniq = np.unique(sessions)
    order = np.random.default_rng(seed).permutation(uniq)
    return {int(s): i % n_folds for i, s in enumerate(order)}


def fold_of(groups: np.ndarray, n_folds: int = N_FOLDS, seed: int = FOLD_SEED) -> np.ndarray:
    """Fold index of every window, from its session group."""
    mapping = session_folds(groups, n_folds, seed)
    return np.array([mapping[int(g)] for g in groups], dtype=np.int64)
