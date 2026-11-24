"""Command line: ``.venv/bin/python -m aura <command>``.

Commands:
    convert   Excel files in data/raw to parquet in data/parquet (once).
    cv        Session-disjoint cross-validation of a preset; writes runs/<run>/oof*.
    submit    Fit a preset on every session, predict the test set; writes runs/<run>/test.npy and
              submissions/<run>.csv.
    blend     Average the probabilities of several runs (OOF score and submission).
    compare   Paired bootstrap of two runs' OOF predictions (the adoption rule).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from aura.adapters.run_store import RunStore, git_sha
from aura.adapters.sessions import ParquetSessions, convert_xlsx
from aura.adapters.submission_csv import CsvSubmission
from aura.application.crossval import cross_validate, fit_and_predict, write_submission
from aura.domain.decision import DECISIONS
from aura.domain.labels import GESTURES, decode
from aura.domain.metric import macro_f1, paired_bootstrap, per_class_f1
from aura.domain.windows import CropPlan
from aura.interfaces.models import PRESETS, factory

RAW = Path("data/raw")
PARQUET = Path("data/parquet")
RUNS = Path("runs")
SUBMISSIONS = Path("submissions")


def _positions(text: str) -> tuple[float, ...]:
    return tuple(float(p) for p in text.split(","))


def _source() -> ParquetSessions:
    return ParquetSessions(PARQUET, RAW / "sample_submission.csv")


def _factory(args: argparse.Namespace):
    return factory(args.model, args.seed)


def _run_name(args: argparse.Namespace) -> str:
    return args.run or args.model + (f"-s{args.seed}" if args.seed else "")


def _submission_path(run: str, decision: str) -> Path:
    return SUBMISSIONS / (f"{run}.csv" if decision == "argmax" else f"{run}-{decision}.csv")


def cmd_convert(_: argparse.Namespace) -> None:
    """Convert the Excel files."""
    written = convert_xlsx(RAW, PARQUET)
    print(f"wrote {len(written)} parquet files to {PARQUET}")


def cmd_cv(args: argparse.Namespace) -> None:
    """Cross-validate one preset and record the run."""
    source = _source()
    train = source.train(CropPlan(positions=_positions(args.train_positions)))
    evaluation = source.train(CropPlan(positions=(args.eval_position,)))
    folds = [int(f) for f in args.folds.split(",")] if args.folds else None
    start = time.time()
    cv = cross_validate(_factory(args), train, evaluation, folds)
    ran = np.isin(cv.folds, folds) if folds else np.ones(len(cv.labels), dtype=bool)
    score = macro_f1(cv.labels[ran], cv.predictions[ran])
    fold_scores = [
        round(s, 4) for k, s in zip(np.unique(cv.folds), cv.fold_scores(), strict=True) if ran[cv.folds == k].all()
    ]
    sessions = {g: round(s, 3) for g, s in cv.session_scores().items() if ran[cv.groups == g].all()}
    store = RunStore(RUNS / _run_name(args))
    if not folds:
        store.save_oof(cv.probs, evaluation.ids, cv.labels, cv.groups)
    meta = store.update_meta(
        model=args.model,
        seed=args.seed,
        train_positions=args.train_positions,
        eval_position=args.eval_position,
        folds=folds or "all",
        n_train_windows=len(train),
        n_eval_windows=int(ran.sum()),
        cv_macro_f1=round(score, 4),
        cv_macro_f1_balanced=round(macro_f1(cv.labels[ran], DECISIONS["balanced"](cv.probs[ran], cv.groups[ran])), 4),
        fold_macro_f1=fold_scores,
        class_f1=dict(zip(GESTURES, per_class_f1(cv.labels[ran], cv.predictions[ran]).round(4).tolist(), strict=True)),
        session_macro_f1=sessions,
        seconds=round(time.time() - start, 1),
        git=git_sha(),
    )
    print(
        json.dumps(
            {
                k: meta[k]
                for k in ("model", "cv_macro_f1", "cv_macro_f1_balanced", "fold_macro_f1", "class_f1", "seconds")
            },
            indent=1,
        )
    )
    worst = sorted(sessions.items(), key=lambda kv: kv[1])[:5]
    print("weakest sessions:", worst)


def cmd_submit(args: argparse.Namespace) -> None:
    """Fit on every session and write the submission."""
    source = _source()
    train = source.train(CropPlan(positions=_positions(args.train_positions)))
    test = source.test()
    name = _run_name(args)
    probs = fit_and_predict(_factory(args), train, test)
    store = RunStore(RUNS / name)
    store.save_test(probs)
    path = _submission_path(name, args.decision)
    gestures = write_submission(CsvSubmission(path), test, DECISIONS[args.decision](probs, test.groups))
    store.update_meta(
        model=args.model,
        seed=args.seed,
        submit_train_positions=args.train_positions,
        decision=args.decision,
        submission=str(path),
        test_counts=dict(Counter(gestures)),
        git_submit=git_sha(),
    )
    print(f"wrote {path}; predicted counts {dict(Counter(gestures))}")


def cmd_blend(args: argparse.Namespace) -> None:
    """Average several runs' probabilities."""
    names = args.runs.split(",")
    weights = np.array([float(w) for w in args.weights.split(",")]) if args.weights else np.ones(len(names))
    weights = weights / weights.sum()
    stores = [RunStore(RUNS / n) for n in names]
    oofs = [s.load_oof() for s in stores]
    probs = sum(w * o[0] for w, o in zip(weights, oofs, strict=True))
    labels, groups = oofs[0][1], oofs[0][2]
    for n, o in zip(names, oofs, strict=True):
        print(f"{n}: {macro_f1(labels, o[0].argmax(1)):.4f}")
    balanced_score = macro_f1(labels, DECISIONS["balanced"](probs, groups))
    print(f"blend: {macro_f1(labels, probs.argmax(1)):.4f} (balanced {balanced_score:.4f})")
    if args.out:
        out = RunStore(RUNS / args.out)
        out.save_oof(probs, json.loads((stores[0].root / "oof_ids.json").read_text()), labels, groups)
        meta = {
            "blend_of": names,
            "weights": weights.round(4).tolist(),
            "cv_macro_f1": round(macro_f1(labels, probs.argmax(1)), 4),
            "git": git_sha(),
        }
        if all((s.root / "test.npy").exists() for s in stores):
            test_probs = sum(w * s.load_test() for w, s in zip(weights, stores, strict=True))
            out.save_test(test_probs)
            test = _source().test()
            path = _submission_path(args.out, args.decision)
            gestures = write_submission(CsvSubmission(path), test, DECISIONS[args.decision](test_probs, test.groups))
            meta.update(decision=args.decision, submission=str(path), test_counts=dict(Counter(gestures)))
            print(f"wrote {path}; predicted counts {dict(Counter(gestures))}")
        out.update_meta(**meta)


def cmd_compare(args: argparse.Namespace) -> None:
    """Paired bootstrap of two runs (new minus base)."""
    base, labels, groups = RunStore(RUNS / args.base).load_oof()
    new, labels_new, _ = RunStore(RUNS / args.new).load_oof()
    ids = [json.loads((RUNS / r / "oof_ids.json").read_text()) for r in (args.base, args.new)]
    if ids[0] != ids[1] or not np.array_equal(labels, labels_new):
        raise SystemExit("runs were evaluated on different windows (eval position or folds differ)")
    decide = DECISIONS[args.decision]
    base_codes, new_codes = decide(base, groups), decide(new, groups)
    result = paired_bootstrap(labels, base_codes, new_codes, groups)
    print(
        f"{args.new} - {args.base}: gain {result.gain:+.4f}, 95% CI [{result.low:+.4f}, {result.high:+.4f}], "
        f"sessions losing {int((result.group_gains < 0).sum())}/{len(result.group_gains)}, adopt={result.adopt}"
    )
    print("predicted counts base", dict(Counter(decode(base_codes))), "new", dict(Counter(decode(new_codes))))


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and dispatch."""
    parser = argparse.ArgumentParser(
        prog="aura", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("convert").set_defaults(func=cmd_convert)
    for name, func in (("cv", cmd_cv), ("submit", cmd_submit)):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True, choices=sorted(PRESETS))
        p.add_argument(
            "--train-positions", default="0.3,0.4,0.5,0.6,0.7", help="crop positions of the training windows"
        )
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--run", help="run folder name (default: model name)")
        if name == "submit":
            p.add_argument("--decision", choices=sorted(DECISIONS), default="argmax")
        if name == "cv":
            p.add_argument("--eval-position", type=float, default=0.5, help="crop position of the evaluation windows")
            p.add_argument("--folds", help="comma-separated fold indices for a quick look (not saved as OOF)")
        p.set_defaults(func=func)
    p = sub.add_parser("blend")
    p.add_argument("--runs", required=True)
    p.add_argument("--weights")
    p.add_argument("--out", help="save the blend as a run and, if every run has test.npy, a submission")
    p.add_argument("--decision", choices=sorted(DECISIONS), default="argmax")
    p.set_defaults(func=cmd_blend)
    p = sub.add_parser("compare")
    p.add_argument("--base", required=True)
    p.add_argument("--new", required=True)
    p.add_argument("--decision", choices=sorted(DECISIONS), default="argmax")
    p.set_defaults(func=cmd_compare)
    args = parser.parse_args(argv)
    args.func(args)
