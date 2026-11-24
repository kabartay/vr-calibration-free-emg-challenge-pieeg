"""Competition files: the Excel originals, their parquet cache, and windows cut from them."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from aura.domain.labels import encode
from aura.domain.windows import EMG_CHANNELS, IMU_CHANNELS, CropPlan, Window, WindowSet, centred, crop_segment

GUIDED = "guided"
"""``label_source`` of the rows that correspond to test actions (data page)."""

_SIGNAL_COLUMNS = ["t", *EMG_CHANNELS, *IMU_CHANNELS]


def convert_xlsx(raw_dir: Path, parquet_dir: Path) -> list[Path]:
    """Convert every ``train/*.xlsx`` and ``test/*.xlsx`` to parquet once (Excel parsing takes ~2.5 s a file).

    Args:
        raw_dir: Folder with the unzipped competition files.
        parquet_dir: Output folder; existing files are kept.

    Returns:
        The parquet files written in this call.
    """
    parquet_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for xlsx in sorted(raw_dir.glob("*/*.xlsx")):
        out = parquet_dir / f"{xlsx.stem}.parquet"
        if out.exists():
            continue
        pd.read_excel(xlsx, engine="calamine").to_parquet(out, index=False)
        written.append(out)
    return written


def _number(path: Path) -> int:
    match = re.search(r"_(\d+)$", path.stem)
    if not match:
        raise ValueError(f"no file number in {path}")
    return int(match.group(1))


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

    def train(self, plan: CropPlan) -> WindowSet:
        """Crops of every guided segment of every training session."""
        windows, ids, groups, labels, segments, positions = [], [], [], [], [], []
        files = sorted(self.parquet_dir.glob("train_*.parquet"), key=_number)
        if not files:
            raise FileNotFoundError(f"no train_*.parquet in {self.parquet_dir}; run `python -m aura convert`")
        for path in files:
            session = _number(path)
            frame = pd.read_parquet(path)
            t = frame["t"].to_numpy(np.float64)
            emg = frame[list(EMG_CHANNELS)].to_numpy(np.float64)
            imu = frame[list(IMU_CHANNELS)].to_numpy(np.float64)
            for seg_index, (a, b, label) in enumerate(guided_segments(frame)):
                for crop in crop_segment(t[a:b], plan):
                    lo, hi = a + crop.start, a + crop.stop
                    windows.append(centred(Window(emg[lo:hi], imu[lo:hi], t[lo:hi])))
                    ids.append(f"s{session}_g{seg_index}_p{crop.position:g}")
                    groups.append(session)
                    labels.append(label)
                    segments.append(session * 1000 + seg_index)
                    positions.append(crop.position)
        return WindowSet(
            windows=windows,
            ids=ids,
            groups=np.array(groups),
            labels=encode(labels),
            segments=np.array(segments),
            positions=np.array(positions),
        )

    def test(self) -> WindowSet:
        """Test actions in ``sample_submission.csv`` order; the group is the test file number."""
        by_id: dict[str, tuple[Window, int]] = {}
        for path in sorted(self.parquet_dir.glob("test_*.parquet"), key=_number):
            frame = pd.read_parquet(path)
            for action_id, rows in frame.groupby("action_id", sort=False):
                values = rows[_SIGNAL_COLUMNS].to_numpy(np.float64)
                window = Window(emg=values[:, 1:9], imu=values[:, 9:15], t=values[:, 0])
                by_id[str(action_id)] = (centred(window), _number(path))
        order = pd.read_csv(self.sample_submission)["action_id"].astype(str).tolist()
        missing = [a for a in order if a not in by_id]
        if missing:
            raise ValueError(f"{len(missing)} test actions missing from the files, e.g. {missing[:3]}")
        return WindowSet(
            windows=[by_id[a][0] for a in order],
            ids=order,
            groups=np.array([by_id[a][1] for a in order]),
            positions=np.full(len(order), np.nan),
        )
