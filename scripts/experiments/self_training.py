"""Unsupervised adaptation to one recording: per-file self-training on top of a cross-person model.

Within one person the gestures separate far better than across people. A test file is one person's
whole session (test_3 about two), so we can fit a small classifier on that file alone, using the
cross-person model's balanced predictions as pseudo-labels, and iterate:

1. ``P0``: out-of-fold probabilities of the cross-person model for one held-out session.
2. Features standardised within the session.
3. Pseudo-labels: Sinkhorn-balanced ``P`` (protocol mix), confidence = max probability.
4. Cross-fitted logistic regression inside the session (K parts: fit on the others, predict the part),
   so no window is predicted by a model that saw its own pseudo-label.
5. ``P = normalise(P0^(1-w) * P1^w)``; repeat from 3.

The score is the balanced decision on the final ``P``, on the same 1,679 windows as the CV runs.

Result (2026-11-25, `lgbm-cov`): every setting loses to plain balancing by 0.04-0.07 (DESIGN 5.7).

Usage: .venv/bin/python scripts/experiments/self_training.py --run lgbm-cov
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from aura.adapters.run_store import RunStore
from aura.adapters.sessions import ParquetSessions
from aura.domain.decision import PROTOCOL_PRIOR, TEMPERATURE, balanced, sinkhorn
from aura.domain.features import FeatureConfig, feature_matrix, standardise_within_groups
from aura.domain.metric import macro_f1, paired_bootstrap
from aura.domain.windows import CropPlan


def adapt_session(
    x: np.ndarray, p0: np.ndarray, rounds: int, weight: float, c: float, parts: int, seed: int = 0
) -> np.ndarray:
    """Self-train on one session's windows; returns adapted probabilities."""
    rng = np.random.default_rng(seed)
    fold = rng.permutation(len(x)) % parts
    p = p0.copy()
    for _ in range(rounds):
        q = sinkhorn(p, PROTOCOL_PRIOR, temperature=TEMPERATURE)
        labels, conf = q.argmax(1), q.max(1)
        p1 = np.zeros_like(p0)
        for k in range(parts):
            tr, te = fold != k, fold == k
            present = np.unique(labels[tr])
            model = LogisticRegression(C=c, max_iter=2000)
            model.fit(x[tr], labels[tr], sample_weight=conf[tr])
            p1[np.ix_(te, present)] = model.predict_proba(x[te])
        p1 = np.clip(p1, 1e-4, None)
        p = np.exp((1 - weight) * np.log(np.clip(p0, 1e-6, None)) + weight * np.log(p1))
        p /= p.sum(1, keepdims=True)
    return p


def main() -> None:
    """Grid over rounds, weight and regularisation; prints macro F1 per setting."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="lgbm-cov")
    args = ap.parse_args()
    oof = RunStore(Path("runs") / args.run).load_oof()
    p0, y, g = oof.probs, oof.labels, oof.groups
    source = ParquetSessions(Path("data/parquet"), Path("data/raw/sample_submission.csv"))
    ev = source.train(CropPlan(positions=(0.5,)))
    if not (np.array_equal(ev.labels, y) and np.array_equal(ev.groups, g)):
        raise SystemExit(f"{args.run} was not evaluated on the centre windows")
    config = FeatureConfig(emg_cov=True)
    x = standardise_within_groups(feature_matrix(ev.windows, config), g)
    base = balanced(p0, g)
    print(f"{args.run}: argmax {macro_f1(y, p0.argmax(1)):.4f} balanced {macro_f1(y, base):.4f}")
    for rounds, weight, c, parts in [(1, 0.5, 0.1, 5), (3, 0.5, 0.1, 5), (3, 0.7, 0.1, 5), (5, 0.7, 0.1, 5),
                                     (3, 0.5, 0.03, 5), (3, 0.5, 0.3, 5), (3, 0.7, 0.1, 10)]:  # fmt: skip
        p = np.zeros_like(p0)
        for s in np.unique(g):
            m = g == s
            p[m] = adapt_session(x[m], p0[m], rounds, weight, c, parts)
        pred = balanced(p, g)
        cmp = paired_bootstrap(y, base, pred, g, n_resamples=500)
        print(f"rounds={rounds} w={weight} C={c} K={parts}: balanced {macro_f1(y, pred):.4f} "
              f"argmax {macro_f1(y, p.argmax(1)):.4f} gain {cmp.gain:+.4f} CI [{cmp.low:+.4f}, {cmp.high:+.4f}] "
              f"losing {(cmp.group_gains < 0).sum()}/28")  # fmt: skip


if __name__ == "__main__":
    main()
