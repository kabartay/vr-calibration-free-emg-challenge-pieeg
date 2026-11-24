"""From probabilities to one gesture per window.

``argmax`` is the calibration-free decision: each window on its own, as on the live device.

``balanced`` is transductive: within one recording (a test file, a validation session) it rescales the
probabilities so that the predicted class shares match the protocol's mix (30 long rests and 6 of each
gesture per session; DATA.md), by Sinkhorn iterations, then takes the arg-max. It uses every window of
the recording at once, so it is "batch processing" in the sense of rules section 9: allowed, but it must
be disclosed and it cannot run live. Never adopted without the owner's yes.
"""

from __future__ import annotations

import numpy as np

from aura.domain.labels import GESTURES

PROTOCOL_PRIOR: np.ndarray = np.array([30, 6, 6, 6, 6, 6], dtype=float) / 60
"""Class shares of the test-like segments of one session: rest, then each gesture."""


def argmax(probs: np.ndarray) -> np.ndarray:
    """Most probable class per window."""
    return probs.argmax(axis=1)


TEMPERATURE: float = 0.3
"""Sharpening before balancing (entropic transport at this temperature). On the lgbm OOF (2026-11-24):
1.0 gives 0.611, 0.3 gives 0.618, 0.2 gives 0.618, 0.05 gives 0.576."""


def sinkhorn(probs: np.ndarray, prior: np.ndarray, iterations: int = 200, temperature: float = 1.0) -> np.ndarray:
    """Rescale one recording's probabilities so column sums match ``prior * n`` and rows sum to one.

    ``probs ** (1 / temperature)`` is balanced, so a low temperature approaches a hard assignment of
    exactly ``prior * n`` windows per class.
    """
    q = np.clip(probs, 1e-9, None).astype(np.float64) ** (1.0 / temperature)
    q /= q.sum(axis=1, keepdims=True)
    target = prior * len(q)
    for _ in range(iterations):
        q *= (target / q.sum(axis=0))[None, :]
        q /= q.sum(axis=1, keepdims=True)
    return q


def balanced(
    probs: np.ndarray, groups: np.ndarray, prior: np.ndarray = PROTOCOL_PRIOR, temperature: float = TEMPERATURE
) -> np.ndarray:
    """Arg-max after per-group Sinkhorn balancing to ``prior`` (see module docstring)."""
    assert probs.shape[1] == len(GESTURES)
    out = np.empty(len(probs), dtype=np.int64)
    for g in np.unique(groups):
        m = groups == g
        out[m] = sinkhorn(probs[m], prior, temperature=temperature).argmax(axis=1)
    return out


def argmax_decision(probs: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """:func:`argmax` with the common decision signature (``groups`` unused)."""
    del groups
    return argmax(probs)


DECISIONS = {"argmax": argmax_decision, "balanced": balanced}
"""Decision rules by name; every one maps ``(probs, groups)`` to class codes."""
