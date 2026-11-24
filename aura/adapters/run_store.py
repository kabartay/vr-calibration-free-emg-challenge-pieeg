"""``runs/<name>/``: out-of-fold and test probabilities with a ``meta.json``, the record every experiment leaves."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def git_sha() -> str:
    """Short commit of the working tree, with ``+dirty`` when there are uncommitted changes."""
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout
        dirty = subprocess.run(["git", "status", "--porcelain", "aura"], capture_output=True, text=True).stdout
        return sha.strip() + ("+dirty" if dirty.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


@dataclass
class RunStore:
    """One run folder.

    Files: ``oof.npy`` (evaluation-window probabilities), ``oof_ids.json``, ``test.npy`` (test
    probabilities in ``sample_submission.csv`` order) and ``meta.json``.
    """

    root: Path

    def save_oof(self, probs: np.ndarray, ids: list[str], labels: np.ndarray, groups: np.ndarray) -> None:
        """Save out-of-fold probabilities with ids, labels and sessions."""
        self.root.mkdir(parents=True, exist_ok=True)
        np.save(self.root / "oof.npy", probs.astype(np.float32))
        np.save(self.root / "oof_labels.npy", labels)
        np.save(self.root / "oof_groups.npy", groups)
        (self.root / "oof_ids.json").write_text(json.dumps(ids))

    def save_test(self, probs: np.ndarray) -> None:
        """Save test probabilities."""
        self.root.mkdir(parents=True, exist_ok=True)
        np.save(self.root / "test.npy", probs.astype(np.float32))

    def update_meta(self, **fields: Any) -> dict[str, Any]:
        """Merge ``fields`` into ``meta.json`` and return the result."""
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / "meta.json"
        meta = json.loads(path.read_text()) if path.exists() else {}
        meta.update(fields)
        path.write_text(json.dumps(meta, indent=2, default=str) + "\n")
        return meta

    def load_oof(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(probs, labels, groups)`` of the evaluation windows."""
        return (
            np.load(self.root / "oof.npy"),
            np.load(self.root / "oof_labels.npy"),
            np.load(self.root / "oof_groups.npy"),
        )

    def load_test(self) -> np.ndarray:
        """Test probabilities."""
        return np.load(self.root / "test.npy")
