"""Windows: the unit the models see, and how they are cut from labelled segments.

A test action is one window of at most 1.4 s with every channel mean-centred (data page, v2). Training
windows are cut from the guided segments of the full sessions the same way, so a model never sees a
signal property the test files do not have (absolute offsets, gravity direction, orientation angles).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EMG_CHANNELS: tuple[str, ...] = tuple(f"ch{i}" for i in range(1, 9))
"""The eight EMG channels, in file order."""

IMU_CHANNELS: tuple[str, ...] = ("ax", "ay", "az", "gx", "gy", "gz")
"""Accelerometer (g) and gyroscope (deg/s) axes present in the test files."""

WINDOW_SECONDS: float = 1.4
"""Length of a test action: ``t`` runs from 0 to just under 1.4 s."""


@dataclass(frozen=True)
class Window:
    """One mean-centred action window.

    Attributes:
        emg: ``(n, 8)`` EMG samples, one row per file row, centred per channel.
        imu: ``(n, 6)`` accelerometer and gyroscope samples, centred per channel. The IMU is
            sampled more slowly than the EMG; between updates the files repeat the last value.
        t: ``(n,)`` seconds since the window start (quantised by the device's packets).
    """

    emg: np.ndarray
    imu: np.ndarray
    t: np.ndarray

    @property
    def n(self) -> int:
        """Number of rows."""
        return int(self.emg.shape[0])

    @property
    def duration(self) -> float:
        """Last minus first time stamp, in seconds."""
        return float(self.t[-1] - self.t[0]) if self.n else 0.0


def centred(window: Window) -> Window:
    """Return the window with every channel mean-centred and ``t`` starting at 0.

    This reproduces the test-file preprocessing; applying it to a test window changes nothing.
    """
    return Window(
        emg=window.emg - window.emg.mean(axis=0, keepdims=True),
        imu=window.imu - window.imu.mean(axis=0, keepdims=True),
        t=window.t - window.t[0],
    )


@dataclass(frozen=True)
class CropPlan:
    """Where to cut 1.4 s windows inside a labelled segment.

    A gesture segment lasts about 3 s and a long rest about 1.55 s, so a segment has ``slack`` =
    duration - 1.4 s of freedom. Each position is a fraction of that slack: 0 cuts at the segment
    start, 1 ends the window at the segment end.

    Attributes:
        positions: Fractions in ``[0, 1]``; one window is cut per position.
        min_seconds: Segments shorter than this are skipped (the short 0.75 s rests never reach
            the test set, which holds 30 rest and 30 gesture actions per session).
        length: Window length in seconds.
    """

    positions: tuple[float, ...] = (0.0,)
    min_seconds: float = 1.2
    length: float = WINDOW_SECONDS

    def __post_init__(self) -> None:
        if not self.positions or any(not 0.0 <= p <= 1.0 for p in self.positions):
            raise ValueError(f"positions must be non-empty fractions in [0, 1]: {self.positions}")


@dataclass(frozen=True)
class Crop:
    """A window cut from a segment, as row bounds ``[start, stop)`` and the position used."""

    start: int
    stop: int
    position: float


def crop_segment(t: np.ndarray, plan: CropPlan) -> list[Crop]:
    """Cut windows from one segment's time stamps.

    A window holds the rows with ``t0 <= t < t0 + plan.length``, matching a test action whose
    ``t`` restarts at 0 and stays below 1.4 s.

    Args:
        t: Monotonic time stamps of the segment's rows, in seconds.
        plan: Positions and minimum segment length.

    Returns:
        One crop per position, or an empty list when the segment is shorter than
        ``plan.min_seconds``. A segment shorter than ``plan.length`` gives its whole span.
    """
    if t.size == 0:
        return []
    duration = float(t[-1] - t[0])
    if duration < plan.min_seconds:
        return []
    slack = max(duration - plan.length, 0.0)
    crops = []
    for position in plan.positions:
        t0 = t[0] + position * slack
        start = int(np.searchsorted(t, t0, side="left"))
        stop = int(np.searchsorted(t, t0 + plan.length, side="left"))
        if stop > start:
            crops.append(Crop(start, stop, position))
    return crops


@dataclass
class WindowSet:
    """Windows with their bookkeeping, aligned by index.

    Attributes:
        windows: The windows.
        ids: One identifier per window (``action_id`` for test, ``s{session}_g{segment}_p{pos}``
            for training crops).
        groups: Validation group of each window: the session number for training, the file
            number for test. Never a model input (rules, section 4).
        labels: Gesture codes, or ``None`` for test windows.
        segments: Segment key of each window, so crops of one segment can be counted once.
        positions: Crop position of each window (``nan`` for test windows).
    """

    windows: list[Window]
    ids: list[str]
    groups: np.ndarray
    labels: np.ndarray | None = None
    segments: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    positions: np.ndarray = field(default_factory=lambda: np.empty(0))

    def __len__(self) -> int:
        return len(self.windows)

    def subset(self, index: np.ndarray) -> WindowSet:
        """Return the windows at ``index`` (integer positions or a boolean mask)."""
        idx = np.flatnonzero(index) if index.dtype == bool else index
        return WindowSet(
            windows=[self.windows[i] for i in idx],
            ids=[self.ids[i] for i in idx],
            groups=self.groups[idx],
            labels=None if self.labels is None else self.labels[idx],
            segments=self.segments[idx] if self.segments.size else self.segments,
            positions=self.positions[idx] if self.positions.size else self.positions,
        )


def resample(x: np.ndarray, length: int) -> np.ndarray:
    """Linearly resample ``(n, c)`` rows to ``(length, c)`` on the row index.

    The device's time stamps arrive in packets (many rows share one ``t``), so the row index is a
    steadier clock than ``t``. Sessions run at 165-250 rows per second; resampling to a fixed length
    gives the networks a constant input shape at the cost of a small frequency stretch.
    """
    n = x.shape[0]
    if n == length:
        return x.astype(np.float32, copy=False)
    src = np.linspace(0.0, 1.0, n)
    dst = np.linspace(0.0, 1.0, length)
    return np.stack([np.interp(dst, src, x[:, c]) for c in range(x.shape[1])], axis=1).astype(np.float32)
