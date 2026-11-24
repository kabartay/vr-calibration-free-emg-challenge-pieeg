"""Gesture classes and their integer codes.

The six labels are the exact strings of the training files and the submission. The order fixes the
column order of every probability matrix in the repository.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

GESTURES: tuple[str, ...] = ("rest", "fist", "open", "pinch", "point", "thumb-up")
"""Prediction classes; index ``i`` is column ``i`` of every probability matrix."""

REST: int = 0
"""Code of the ``rest`` class (about half of the test actions)."""

_CODE: dict[str, int] = {name: i for i, name in enumerate(GESTURES)}


def encode(labels: Iterable[str]) -> np.ndarray:
    """Map gesture names to integer codes.

    Args:
        labels: Gesture names, each one of :data:`GESTURES`.

    Returns:
        ``int64`` array of codes.

    Raises:
        KeyError: If a label is not a known gesture.
    """
    return np.fromiter((_CODE[name] for name in labels), dtype=np.int64)


def decode(codes: Sequence[int] | np.ndarray) -> list[str]:
    """Map integer codes back to gesture names.

    Args:
        codes: Codes in ``range(len(GESTURES))``.

    Returns:
        The gesture names, in order.
    """
    return [GESTURES[int(c)] for c in codes]
