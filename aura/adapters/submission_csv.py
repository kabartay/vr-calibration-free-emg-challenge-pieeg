"""``submission.csv`` in the format of ``sample_submission.csv``: ``action_id,gesture``.

The Evaluation page shows the header ``ID,gesture``; the sample file, which the page says to follow,
uses ``action_id``. The sample's header wins.
"""

from __future__ import annotations

import csv
from pathlib import Path

from aura.domain.labels import GESTURES

HEADER = ("action_id", "gesture")


class CsvSubmission:
    """:class:`aura.application.ports.SubmissionSink` writing one CSV file."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def write(self, ids: list[str], gestures: list[str]) -> None:
        """Validate (no duplicates, known labels, equal lengths) and write."""
        if len(ids) != len(gestures):
            raise ValueError(f"{len(ids)} ids but {len(gestures)} gestures")
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate action_id")
        unknown = set(gestures) - set(GESTURES)
        if unknown:
            raise ValueError(f"unknown gestures {sorted(unknown)}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(HEADER)
            writer.writerows(zip(ids, gestures, strict=True))
