"""Session-disjoint folds.

The files carry no participant identifier, so the session (one training file) is the validation
group. If one person recorded several sessions, session-disjoint folds still leak that person and
overstate cross-person accuracy; docs/DATA.md records what is known about this. The public leaderboard
(2026-11-25) agreed with this CV to within 0.06, so the leak, if any, is small.

Contents:
    N_FOLDS, FOLD_SEED: Fixed for the life of the competition.
    session_folds, fold_of: Session-to-fold assignment.
"""

from __future__ import annotations

from typing import Final

import numpy as np

from aura.domain.errors import ConfigError

N_FOLDS: Final[int] = 7
"""Folds over the 28 training sessions: four held-out sessions each."""

FOLD_SEED: Final[int] = 20261124
"""Fixed for the life of the competition so every run uses the same folds."""


def session_folds(sessions: np.ndarray, n_folds: int = N_FOLDS, seed: int = FOLD_SEED) -> dict[int, int]:
    """Assign each session to a fold by a seeded permutation.

    Args:
        sessions: Session numbers (any order, duplicates allowed).
        n_folds: Number of folds.
        seed: Permutation seed.

    Returns:
        Mapping from session number to fold index.

    Raises:
        ConfigError: If there are fewer sessions than folds.
    """
    uniq = np.unique(sessions)
    if len(uniq) < n_folds:
        raise ConfigError(f"{len(uniq)} sessions cannot fill {n_folds} folds")
    order = np.random.default_rng(seed).permutation(uniq)
    return {int(s): i % n_folds for i, s in enumerate(order)}


def fold_of(groups: np.ndarray, n_folds: int = N_FOLDS, seed: int = FOLD_SEED) -> np.ndarray:
    """Fold index of every window, from its session group."""
    mapping = session_folds(groups, n_folds, seed)
    return np.array([mapping[int(g)] for g in groups], dtype=np.int64)
