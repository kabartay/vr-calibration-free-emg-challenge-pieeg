"""Windows: the unit every model sees, and how windows are cut from labelled segments.

A test action is one window of at most 1.4 s with every channel mean-centred (data page, v2). Training
windows are cut from the guided segments of the full sessions the same way, so a model never sees a
signal property the test files lack (absolute offsets, gravity direction, orientation angles).

Contents:
    EMG_CHANNELS, IMU_CHANNELS, WINDOW_SECONDS: Signal layout constants.
    Window: One window of EMG, IMU and time stamps (validated shapes, identity-hashed).
    centred: The test preprocessing (per-channel mean removal, ``t`` from 0).
    CropPlan, Crop, crop_segment: Where 1.4 s windows are cut inside a segment.
    WindowSet: Windows with ids, groups, labels and crop bookkeeping, aligned by index.
    resample: Fixed-length resampling on the row index (network inputs).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final

import numpy as np

from aura.domain.errors import ConfigError, DataError

EMG_CHANNELS: Final[tuple[str, ...]] = tuple(f"ch{i}" for i in range(1, 9))
"""The eight EMG channels, in file order."""

IMU_CHANNELS: Final[tuple[str, ...]] = ("ax", "ay", "az", "gx", "gy", "gz")
"""Accelerometer (g) and gyroscope (deg/s) axes present in the test files."""

AUX_COLUMNS: Final[tuple[str, ...]] = (
    "thumb_curl", "index_curl", "middle_curl", "ring_curl", "pinky_curl", "pinch", "openness", "thumb_up",
)  # fmt: skip
"""Camera hand-tracking values of the training files. Never model inputs (rules); usable only as auxiliary
training targets, whose predictions from EMG/IMU may then feed the classifier (DESIGN 5.13)."""

WINDOW_SECONDS: Final[float] = 1.4
"""Length of a test action: ``t`` runs from 0 to just under 1.4 s."""


@dataclass(frozen=True, eq=False)
class Window:
    """One action window.

    Windows compare and hash by identity (``eq=False``): two windows with equal samples are still two
    actions, and identity hashing lets caches hold windows as weak keys.

    Attributes:
        emg: ``(n, 8)`` EMG samples, one row per file row.
        imu: ``(n, 6)`` accelerometer and gyroscope samples. The IMU is sampled more slowly than the
            EMG; between updates the files repeat the last value.
        t: ``(n,)`` seconds (quantised by the device's packets).

    Raises:
        DataError: If the arrays have the wrong shapes or disagree on ``n``, or the window is empty.
    """

    emg: np.ndarray
    imu: np.ndarray
    t: np.ndarray

    def __post_init__(self) -> None:
        n = self.emg.shape[0] if self.emg.ndim == 2 else -1
        if self.emg.ndim != 2 or self.emg.shape[1] != len(EMG_CHANNELS):
            raise DataError(f"emg must be (n, {len(EMG_CHANNELS)}); got {self.emg.shape}")
        if self.imu.shape != (n, len(IMU_CHANNELS)):
            raise DataError(f"imu must be ({n}, {len(IMU_CHANNELS)}); got {self.imu.shape}")
        if self.t.shape != (n,):
            raise DataError(f"t must be ({n},); got {self.t.shape}")
        if n == 0:
            raise DataError("a window needs at least one row")

    @property
    def n(self) -> int:
        """Number of rows."""
        return int(self.emg.shape[0])

    @property
    def duration(self) -> float:
        """Last minus first time stamp, in seconds."""
        return float(self.t[-1] - self.t[0])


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
    start, 1 ends the window at the segment end, 0.5 is the centre (where the test windows were cut).

    Attributes:
        positions: Fractions in ``[0, 1]``; one window is cut per position.
        min_seconds: Segments shorter than this are skipped (the short 0.75 s rests never reach
            the test set, which holds 30 rest and 30 gesture actions per session).
        length: Window length in seconds.

    Raises:
        ConfigError: If ``positions`` is empty or leaves ``[0, 1]``, or a length is not positive.
    """

    positions: tuple[float, ...] = (0.5,)
    min_seconds: float = 1.2
    length: float = WINDOW_SECONDS

    def __post_init__(self) -> None:
        if not self.positions or any(not 0.0 <= p <= 1.0 for p in self.positions):
            raise ConfigError(f"crop positions must be non-empty fractions in [0, 1]; got {self.positions}")
        if self.length <= 0 or self.min_seconds < 0:
            raise ConfigError(f"length must be > 0 and min_seconds >= 0; got {self.length}, {self.min_seconds}")

    @classmethod
    def parse(cls, text: str) -> CropPlan:
        """Build a plan from comma-separated positions, e.g. ``"0.3,0.5,0.7"``.

        Raises:
            ConfigError: If a position is not a number or is out of range.
        """
        try:
            positions = tuple(float(p) for p in text.split(","))
        except ValueError as error:
            raise ConfigError(f"crop positions must be comma-separated numbers; got {text!r}") from error
        return cls(positions=positions)


@dataclass(frozen=True)
class Crop:
    """A window cut from a segment: row bounds ``[start, stop)`` and the position used."""

    start: int
    stop: int
    position: float


def crop_segment(t: np.ndarray, plan: CropPlan) -> list[Crop]:
    """Cut windows from one segment's time stamps.

    A window holds the rows with ``t0 <= t < t0 + plan.length``, matching a test action whose ``t``
    restarts at 0 and stays below 1.4 s.

    Args:
        t: Non-decreasing time stamps of the segment's rows, in seconds.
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
        segments: Segment key of each window (empty for test windows).
        positions: Crop position of each window (``nan`` for test windows; may be empty).
        aux: ``(n, 8)`` window means of :data:`AUX_COLUMNS` (training only; empty otherwise).

    Raises:
        DataError: If the per-window fields do not all have ``len(windows)`` entries.
    """

    windows: list[Window]
    ids: list[str]
    groups: np.ndarray
    labels: np.ndarray | None = None
    segments: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    positions: np.ndarray = field(default_factory=lambda: np.empty(0))
    aux: np.ndarray = field(default_factory=lambda: np.empty((0, len(AUX_COLUMNS))))

    def __post_init__(self) -> None:
        n = len(self.windows)
        sizes = {"ids": len(self.ids), "groups": len(self.groups)}
        if self.labels is not None:
            sizes["labels"] = len(self.labels)
        if self.segments.size:
            sizes["segments"] = len(self.segments)
        if self.positions.size:
            sizes["positions"] = len(self.positions)
        if self.aux.size:
            sizes["aux"] = len(self.aux)
        bad = {k: v for k, v in sizes.items() if v != n}
        if bad:
            raise DataError(f"WindowSet fields must have {n} entries like `windows`; got {bad}")

    def __len__(self) -> int:
        return len(self.windows)

    @property
    def labelled(self) -> bool:
        """Whether the windows carry labels."""
        return self.labels is not None

    def require_labels(self) -> np.ndarray:
        """The labels, for code that needs them.

        Raises:
            DataError: If the set is unlabelled (test windows).
        """
        if self.labels is None:
            raise DataError("this WindowSet has no labels (test windows cannot be used for training)")
        return self.labels

    def subset(self, index: np.ndarray) -> WindowSet:
        """Return the windows at ``index`` (integer positions or a boolean mask of ``len(self)``)."""
        if index.dtype == bool:
            if index.shape != (len(self),):
                raise DataError(f"boolean mask must have shape ({len(self)},); got {index.shape}")
            idx = np.flatnonzero(index)
        else:
            idx = index
        return WindowSet(
            windows=[self.windows[i] for i in idx],
            ids=[self.ids[i] for i in idx],
            groups=self.groups[idx],
            labels=None if self.labels is None else self.labels[idx],
            segments=self.segments[idx] if self.segments.size else self.segments,
            positions=self.positions[idx] if self.positions.size else self.positions,
            aux=self.aux[idx] if self.aux.size else self.aux,
        )


def resample(x: np.ndarray, length: int) -> np.ndarray:
    """Linearly resample ``(n, c)`` rows to ``(length, c)`` on the row index.

    The device's time stamps arrive in packets (many rows share one ``t``), so the row index is a
    steadier clock than ``t``. Sessions run at 165-250 rows per second; resampling to a fixed length
    gives the networks a constant input shape at the cost of a small frequency stretch.

    Raises:
        ConfigError: If ``length`` is below 2.
    """
    if length < 2:
        raise ConfigError(f"resample length must be at least 2; got {length}")
    n = x.shape[0]
    if n == length:
        return x.astype(np.float32, copy=False)
    if n == 1:
        return np.repeat(x, length, axis=0).astype(np.float32)
    src = np.linspace(0.0, 1.0, n)
    dst = np.linspace(0.0, 1.0, length)
    return np.stack([np.interp(dst, src, x[:, c]) for c in range(x.shape[1])], axis=1).astype(np.float32)


def with_emg_gains(window: Window, gains: np.ndarray) -> Window:
    """A copy of ``window`` with each EMG channel multiplied by its gain (IMU and ``t`` unchanged).

    Models a different electrode contact or skin impedance per channel, the main way a new wearer's
    EMG differs at equal effort; used to augment training windows.

    Raises:
        DataError: If ``gains`` is not one positive value per EMG channel.
    """
    if gains.shape != (len(EMG_CHANNELS),) or (gains <= 0).any():
        raise DataError(f"gains must be {len(EMG_CHANNELS)} positive values; got {gains}")
    return Window(emg=window.emg * gains[None, :], imu=window.imu, t=window.t)


def with_emg_rotation(window: Window, shift: int) -> Window:
    """A copy of ``window`` with the EMG channels rotated by ``shift`` places (``np.roll`` on channels).

    Models an armband worn rotated by one electrode on a new wearer; used to augment training windows.
    """
    return Window(emg=np.roll(window.emg, shift, axis=1), imu=window.imu, t=window.t)
