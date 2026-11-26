"""Competition files: the Excel originals, their parquet cache, and windows cut from them.

Contents:
    GUIDED: The ``label_source`` of rows that correspond to test actions.
    convert_xlsx: One-off Excel to parquet conversion.
    guided_segments: Row bounds and label of each guided segment of a session.
    ParquetSessions: The :class:`aura.application.ports.WindowSource` over the parquet cache.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

from aura.domain.errors import DataError
from aura.domain.labels import encode
from aura.domain.windows import (
    AUX_COLUMNS,
    EMG_CHANNELS,
    IMU_CHANNELS,
    CropPlan,
    Window,
    WindowSet,
    centred,
    crop_segment,
)

GUIDED: Final[str] = "guided"
"""``label_source`` of the rows that correspond to test actions (data page)."""

_SIGNALS: Final[list[str]] = ["t", *EMG_CHANNELS, *IMU_CHANNELS]
_TRAIN_COLUMNS: Final[list[str]] = [*_SIGNALS, "label", "label_source", *AUX_COLUMNS]
_TEST_COLUMNS: Final[list[str]] = ["action_id", *_SIGNALS]
_SEGMENT_KEY: Final[int] = 1000
"""Segment key = session * 1000 + segment index (a session has 75 segments)."""


def convert_xlsx(raw_dir: Path, parquet_dir: Path) -> list[Path]:
    """Convert every ``train/*.xlsx`` and ``test/*.xlsx`` to parquet once (Excel parsing takes ~2.5 s a file).

    Args:
        raw_dir: Folder with the unzipped competition files.
        parquet_dir: Output folder; existing files are kept.

    Returns:
        The parquet files written in this call.

    Raises:
        FileNotFoundError: If ``raw_dir`` holds no Excel files.
        DataError: If an Excel file cannot be parsed (the partial parquet file is removed).
    """
    sources = sorted(raw_dir.glob("*/*.xlsx"))
    if not sources:
        raise FileNotFoundError(f"no */*.xlsx under {raw_dir}; download and unzip the competition data first")
    parquet_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for xlsx in sources:
        out = parquet_dir / f"{xlsx.stem}.parquet"
        if out.exists():
            continue
        try:
            pd.read_excel(xlsx, engine="calamine").to_parquet(out, index=False)
        except Exception as error:  # calamine and pyarrow raise many unrelated types
            out.unlink(missing_ok=True)
            raise DataError(f"could not convert {xlsx}: {error}") from error
        written.append(out)
    return written


def _number(path: Path) -> int:
    """File number of ``train_12.parquet`` -> 12."""
    match = re.search(r"_(\d+)$", path.stem)
    if not match:
        raise DataError(f"no file number in {path.name}")
    return int(match.group(1))


def _read(path: Path, columns: Iterable[str]) -> pd.DataFrame:
    """Read the named columns, with a clear error when one is missing."""
    columns = list(columns)
    try:
        return pd.read_parquet(path, columns=columns)
    except (KeyError, ValueError) as error:
        raise DataError(f"{path.name} lacks one of the columns {columns}: {error}") from error


def guided_segments(frame: pd.DataFrame) -> list[tuple[int, int, str]]:
    """Row bounds ``[start, stop)`` and label of each run of guided rows with one label."""
    guided = frame["label_source"].eq(GUIDED).to_numpy()
    labels = frame["label"].astype(str).to_numpy()
    change = np.ones(len(frame), dtype=bool)
    change[1:] = (guided[1:] != guided[:-1]) | (labels[1:] != labels[:-1])
    starts = np.flatnonzero(change)
    stops = np.append(starts[1:], len(frame))
    return [(int(a), int(b), labels[a]) for a, b in zip(starts, stops, strict=True) if guided[a]]


class ParquetSessions:
    """:class:`aura.application.ports.WindowSource` over the parquet cache.

    Args:
        parquet_dir: Folder written by :func:`convert_xlsx`.
        sample_submission: ``sample_submission.csv``, which fixes the test order.
    """

    def __init__(self, parquet_dir: Path, sample_submission: Path) -> None:
        self.parquet_dir = parquet_dir
        self.sample_submission = sample_submission

    def __repr__(self) -> str:
        return f"ParquetSessions({str(self.parquet_dir)!r})"

    def _files(self, prefix: str) -> list[Path]:
        files = sorted(self.parquet_dir.glob(f"{prefix}_*.parquet"), key=_number)
        if not files:
            raise FileNotFoundError(f"no {prefix}_*.parquet in {self.parquet_dir}; run `python -m aura convert`")
        return files

    def train(self, plan: CropPlan) -> WindowSet:
        """Crops of every guided segment of every training session.

        Raises:
            FileNotFoundError: If the cache is missing.
            DataError: If a file lacks a column or holds an unknown label.
        """
        windows: list[Window] = []
        ids: list[str] = []
        groups: list[int] = []
        labels: list[str] = []
        segments: list[int] = []
        positions: list[float] = []
        aux: list[np.ndarray] = []
        for path in self._files("train"):
            session = _number(path)
            frame = _read(path, _TRAIN_COLUMNS)
            t = frame["t"].to_numpy(np.float64)
            emg = frame[list(EMG_CHANNELS)].to_numpy(np.float64)
            imu = frame[list(IMU_CHANNELS)].to_numpy(np.float64)
            hand = frame[list(AUX_COLUMNS)].to_numpy(np.float64)
            for seg_index, (a, b, label) in enumerate(guided_segments(frame)):
                for crop in crop_segment(t[a:b], plan):
                    lo, hi = a + crop.start, a + crop.stop
                    windows.append(centred(Window(emg[lo:hi], imu[lo:hi], t[lo:hi])))
                    ids.append(f"s{session}_g{seg_index}_p{crop.position:g}")
                    groups.append(session)
                    labels.append(label)
                    segments.append(session * _SEGMENT_KEY + seg_index)
                    positions.append(crop.position)
                    aux.append(
                        np.nan_to_num(np.nanmean(hand[lo:hi], axis=0))
                        if np.isfinite(hand[lo:hi]).any()
                        else np.zeros(len(AUX_COLUMNS))
                    )
        return WindowSet(
            windows=windows,
            ids=ids,
            groups=np.array(groups),
            labels=encode(labels),
            segments=np.array(segments),
            positions=np.array(positions),
            aux=np.array(aux),
        )

    def test(self) -> WindowSet:
        """Test actions in ``sample_submission.csv`` order; the group is the test file number.

        Raises:
            FileNotFoundError: If the cache or the sample submission is missing.
            DataError: If an action is missing, duplicated across files, or a column is absent.
        """
        by_id: dict[str, tuple[Window, int]] = {}
        for path in self._files("test"):
            frame = _read(path, _TEST_COLUMNS)
            for action_id, rows in frame.groupby("action_id", sort=False):
                key = str(action_id)
                if key in by_id:
                    raise DataError(f"action {key} appears in more than one test file")
                values = rows[_SIGNALS].to_numpy(np.float64)
                window = Window(emg=values[:, 1:9], imu=values[:, 9:15], t=values[:, 0])
                by_id[key] = (centred(window), _number(path))
        if not self.sample_submission.exists():
            raise FileNotFoundError(f"{self.sample_submission} not found")
        order = pd.read_csv(self.sample_submission)["action_id"].astype(str).tolist()
        missing = [a for a in order if a not in by_id]
        if missing:
            raise DataError(f"{len(missing)} test actions missing from the files, e.g. {missing[:3]}")
        return WindowSet(
            windows=[by_id[a][0] for a in order],
            ids=order,
            groups=np.array([by_id[a][1] for a in order]),
            positions=np.full(len(order), np.nan),
        )
