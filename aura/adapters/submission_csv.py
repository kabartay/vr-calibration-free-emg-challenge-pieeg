"""``submission.csv`` in the format of ``sample_submission.csv``: ``action_id,gesture``.

The Evaluation page shows the header ``ID,gesture``; the sample file, which the same page says to
follow, uses ``action_id``. The sample's header wins (both public scores so far were accepted with it).

Contents:
    HEADER: The CSV header.
    CsvSubmission: The :class:`aura.application.ports.SubmissionSink`.
"""

from __future__ import annotations

import csv
import os
import tempfile
from pathlib import Path
from typing import Final

from aura.domain.errors import DataError
from aura.domain.labels import GESTURES

HEADER: Final[tuple[str, str]] = ("action_id", "gesture")


class CsvSubmission:
    """:class:`aura.application.ports.SubmissionSink` writing one CSV file atomically.

    Args:
        path: Destination file; its folder is created if needed.
    """

    def __init__(self, path: Path) -> None:
        self.path = path

    def __repr__(self) -> str:
        return f"CsvSubmission({str(self.path)!r})"

    @staticmethod
    def validate(ids: list[str], gestures: list[str]) -> None:
        """Check the rows Kaggle would reject.

        Raises:
            DataError: On unequal lengths, no rows, duplicate ids or unknown gestures.
        """
        if len(ids) != len(gestures):
            raise DataError(f"{len(ids)} ids but {len(gestures)} gestures")
        if not ids:
            raise DataError("a submission needs at least one row")
        if len(set(ids)) != len(ids):
            raise DataError("duplicate action_id in the submission")
        unknown = sorted(set(gestures) - set(GESTURES))
        if unknown:
            raise DataError(f"unknown gestures {unknown}")

    def write(self, ids: list[str], gestures: list[str]) -> None:
        """Validate, then write through a temporary file so a failure never leaves a partial CSV."""
        self.validate(ids, gestures)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".csv.tmp")
        try:
            with os.fdopen(fd, "w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(HEADER)
                writer.writerows(zip(ids, gestures, strict=True))
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
