"""``runs/<name>/``: the record every experiment leaves.

Files of a run:
    ``oof.npy``          out-of-fold probabilities of the evaluation windows, ``(n, 6)`` float32
    ``oof_labels.npy``   true codes of those windows
    ``oof_groups.npy``   their sessions
    ``oof_ids.json``     their ids (two runs are comparable only if these match)
    ``test.npy``         test probabilities in ``sample_submission.csv`` order
    ``meta.json``        settings, scores, git commit

Contents:
    git_sha: The commit a run was made from.
    OutOfFold: The loaded out-of-fold record.
    RunStore: Save and load one run folder.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from aura.domain.errors import RunError


def git_sha() -> str:
    """Short commit of the working tree, with ``+dirty`` when ``aura/`` has uncommitted changes."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "aura"], capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return sha + ("+dirty" if dirty else "")


@dataclass(frozen=True)
class OutOfFold:
    """Out-of-fold record of one run.

    Attributes:
        probs: ``(n, 6)`` probabilities.
        labels: True codes.
        groups: Session of each window.
        ids: Window ids.
    """

    probs: np.ndarray
    labels: np.ndarray
    groups: np.ndarray
    ids: list[str]

    def same_windows(self, other: OutOfFold) -> bool:
        """Whether both records cover the same windows in the same order."""
        return self.ids == other.ids and np.array_equal(self.labels, other.labels)


@dataclass(frozen=True)
class RunStore:
    """One run folder.

    Attributes:
        root: The folder, e.g. ``runs/lgbm-cov``.
    """

    root: Path

    @property
    def name(self) -> str:
        """Run name (the folder name)."""
        return self.root.name

    def has_oof(self) -> bool:
        """Whether a complete out-of-fold record exists."""
        return all((self.root / f).exists() for f in ("oof.npy", "oof_labels.npy", "oof_groups.npy", "oof_ids.json"))

    def has_test(self) -> bool:
        """Whether test probabilities exist."""
        return (self.root / "test.npy").exists()

    def save_oof(self, oof: OutOfFold) -> None:
        """Save an out-of-fold record."""
        if not (len(oof.probs) == len(oof.labels) == len(oof.groups) == len(oof.ids)):
            raise RunError(f"{self.name}: out-of-fold arrays differ in length")
        self.root.mkdir(parents=True, exist_ok=True)
        np.save(self.root / "oof.npy", oof.probs.astype(np.float32))
        np.save(self.root / "oof_labels.npy", oof.labels)
        np.save(self.root / "oof_groups.npy", oof.groups)
        (self.root / "oof_ids.json").write_text(json.dumps(oof.ids))

    def load_oof(self) -> OutOfFold:
        """Load the out-of-fold record.

        Raises:
            RunError: If the run has no complete out-of-fold record.
        """
        if not self.has_oof():
            raise RunError(f"{self.root} has no complete out-of-fold record; run `python -m aura cv` first")
        return OutOfFold(
            probs=np.load(self.root / "oof.npy"),
            labels=np.load(self.root / "oof_labels.npy"),
            groups=np.load(self.root / "oof_groups.npy"),
            ids=json.loads((self.root / "oof_ids.json").read_text()),
        )

    def save_test(self, probs: np.ndarray) -> None:
        """Save test probabilities."""
        self.root.mkdir(parents=True, exist_ok=True)
        np.save(self.root / "test.npy", probs.astype(np.float32))

    def load_test(self) -> np.ndarray:
        """Load test probabilities.

        Raises:
            RunError: If the run has no test probabilities.
        """
        if not self.has_test():
            raise RunError(f"{self.root} has no test.npy; run `python -m aura submit` first")
        return np.load(self.root / "test.npy")

    def meta(self) -> dict[str, Any]:
        """The run's ``meta.json`` (empty if absent)."""
        path = self.root / "meta.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def update_meta(self, **fields: Any) -> dict[str, Any]:
        """Merge ``fields`` into ``meta.json`` and return the result."""
        self.root.mkdir(parents=True, exist_ok=True)
        meta = self.meta() | fields
        (self.root / "meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
        return meta
