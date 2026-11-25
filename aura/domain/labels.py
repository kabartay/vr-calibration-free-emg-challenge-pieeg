"""Gesture classes and their integer codes.

The six labels are the exact strings of the training files and of the submission. Their order fixes
the column order of every probability matrix in the repository.

Contents:
    GESTURES: The class names, in code order.
    REST: The code of ``rest``.
    encode: Names to codes.
    decode: Codes to names.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Final

import numpy as np

from aura.domain.errors import DataError

GESTURES: Final[tuple[str, ...]] = ("rest", "fist", "open", "pinch", "point", "thumb-up")
"""Prediction classes; index ``i`` is column ``i`` of every probability matrix."""

N_CLASSES: Final[int] = len(GESTURES)
"""Number of classes."""

REST: Final[int] = 0
"""Code of the ``rest`` class (about half of the test actions)."""

_CODE: Final[dict[str, int]] = {name: i for i, name in enumerate(GESTURES)}


def encode(labels: Iterable[str]) -> np.ndarray:
    """Map gesture names to integer codes.

    Args:
        labels: Gesture names, each one of :data:`GESTURES`.

    Returns:
        ``int64`` array of codes.

    Raises:
        DataError: If a label is not a known gesture.
    """
    names = list(labels)
    unknown = sorted(set(names) - _CODE.keys())
    if unknown:
        raise DataError(f"unknown gesture labels {unknown}; expected {list(GESTURES)}")
    return np.fromiter((_CODE[name] for name in names), dtype=np.int64, count=len(names))


def decode(codes: Sequence[int] | np.ndarray) -> list[str]:
    """Map integer codes back to gesture names.

    Args:
        codes: Codes in ``range(N_CLASSES)``.

    Returns:
        The gesture names, in order.

    Raises:
        DataError: If a code is outside ``range(N_CLASSES)``.
    """
    values = np.asarray(codes, dtype=np.int64)
    if values.size and (values.min() < 0 or values.max() >= N_CLASSES):
        raise DataError(f"gesture codes must lie in [0, {N_CLASSES}); got {values.min()}..{values.max()}")
    return [GESTURES[int(c)] for c in values]
