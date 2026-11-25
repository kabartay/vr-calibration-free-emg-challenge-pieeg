"""From class probabilities to one gesture per window.

Two rules, both with the signature of :class:`DecisionRule`:

- ``argmax``: the calibration-free decision. Each window on its own, as on the live device.
- ``balanced``: ANALYSIS ONLY, PROHIBITED IN SUBMISSIONS. Within one recording it rescales the
  probabilities to the protocol's class mix (30 long rests and 6 of each gesture per session) by
  Sinkhorn iterations. The host's FAQ of 2026-11-13 forbids using the protocol's class counts or
  proportions ("rebalancing, priors"), so the CLI refuses it for submission files (``SUBMIT_DECISIONS``).
  Measured +0.10 in CV and on the public leaderboard (DESIGN 5.2, 5.6, 5.9).

Contents:
    PROTOCOL_PRIOR, TEMPERATURE: The protocol's class shares and the sharpening temperature.
    DecisionRule: The protocol every rule satisfies.
    argmax, sinkhorn, balanced: The rules and the balancing step.
    DECISIONS: Rules by name, for analysis.
    SUBMIT_DECISIONS: The rules a submission may use (arg-max only).
"""

from __future__ import annotations

from typing import Final, Protocol

import numpy as np

from aura.domain.errors import ConfigError, DataError
from aura.domain.labels import N_CLASSES

PROTOCOL_PRIOR: Final[np.ndarray] = np.array([30, 6, 6, 6, 6, 6], dtype=float) / 60
"""Class shares of the test-like segments of one session: rest, then each gesture."""

TEMPERATURE: Final[float] = 0.3
"""Sharpening before balancing (entropic transport at this temperature). On the ``lgbm`` OOF
(2026-11-24): 1.0 gives 0.611, 0.3 gives 0.618, 0.2 gives 0.618, 0.05 gives 0.576."""


class DecisionRule(Protocol):
    """Maps ``(n, 6)`` probabilities and the recording of each window to ``(n,)`` class codes."""

    def __call__(self, probs: np.ndarray, groups: np.ndarray) -> np.ndarray: ...


def _check(probs: np.ndarray, groups: np.ndarray) -> None:
    if probs.ndim != 2 or probs.shape[1] != N_CLASSES:
        raise DataError(f"probabilities must be (n, {N_CLASSES}); got {probs.shape}")
    if len(groups) != len(probs):
        raise DataError(f"one group per window expected; got {len(groups)} groups for {len(probs)} windows")


def argmax(probs: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Most probable class per window; ``groups`` is ignored (calibration-free)."""
    _check(probs, groups)
    return probs.argmax(axis=1)


def sinkhorn(probs: np.ndarray, prior: np.ndarray, iterations: int = 200, temperature: float = 1.0) -> np.ndarray:
    """Rescale one recording's probabilities so column sums match ``prior * n`` and rows sum to one.

    ``probs ** (1 / temperature)`` is balanced, so a low temperature approaches a hard assignment of
    exactly ``prior * n`` windows per class.

    Raises:
        ConfigError: If ``temperature`` is not positive or ``prior`` does not sum to one.
    """
    if temperature <= 0:
        raise ConfigError(f"temperature must be positive; got {temperature}")
    if not np.isclose(prior.sum(), 1.0):
        raise ConfigError(f"prior must sum to 1; got {prior.sum():.4f}")
    q = np.clip(probs, 1e-9, None).astype(np.float64) ** (1.0 / temperature)
    q /= q.sum(axis=1, keepdims=True)
    target = prior * len(q)
    for _ in range(iterations):
        q *= (target / q.sum(axis=0))[None, :]
        q /= q.sum(axis=1, keepdims=True)
    return q


def balanced(
    probs: np.ndarray,
    groups: np.ndarray,
    prior: np.ndarray = PROTOCOL_PRIOR,
    temperature: float = TEMPERATURE,
) -> np.ndarray:
    """Arg-max after per-recording Sinkhorn balancing to ``prior`` (transductive; see module docstring)."""
    _check(probs, groups)
    out = np.empty(len(probs), dtype=np.int64)
    for g in np.unique(groups):
        m = groups == g
        out[m] = sinkhorn(probs[m], prior, temperature=temperature).argmax(axis=1)
    return out


DECISIONS: Final[dict[str, DecisionRule]] = {"argmax": argmax, "balanced": balanced}
"""Decision rules by name (``cv`` reports both; ``compare`` accepts both for analysis)."""

SUBMIT_DECISIONS: Final[dict[str, DecisionRule]] = {"argmax": argmax}
"""Rules allowed in a submission file (host FAQ 2026-11-13: no class priors or rebalancing)."""
