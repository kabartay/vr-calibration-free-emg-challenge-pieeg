"""Command line: ``.venv/bin/python -m aura <command>``.

Commands:
    convert   Excel files in data/raw to parquet in data/parquet (once).
    cv        Session-disjoint cross-validation of a preset; writes runs/<run>/oof*.
    submit    Fit a preset on every session and predict the test set; writes runs/<run>/test.npy and
              submissions/<run>.csv.
    blend     Average the probabilities of several runs (OOF score and, with --out, a submission).
    compare   Paired bootstrap of two runs' OOF predictions (the adoption rule).
    train     Fit a LightGBM preset on every session and save it to models/<run>/ (weights + config).
    predict   Load a saved model and write the submission (reproduces `submit` from saved weights).

Every deliberate failure (:class:`aura.domain.errors.AuraError`, a missing file) is reported as one line
on stderr with exit status 2; anything else is a bug and keeps its traceback.

Contents:
    Workspace: The folders the commands read and write.
    Command and its subclasses: One class per command.
    main: Parse arguments, run the command, map errors to exit codes.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Final

import numpy as np

from aura.adapters.run_store import OutOfFold, RunStore, git_sha
from aura.adapters.sessions import ParquetSessions, convert_xlsx
from aura.adapters.submission_csv import CsvSubmission
from aura.application.crossval import cross_validate, fit_and_predict, write_submission
from aura.domain.decision import DECISIONS, SUBMIT_DECISIONS
from aura.domain.errors import AuraError, ConfigError, RunError
from aura.domain.labels import decode
from aura.domain.metric import macro_f1, paired_bootstrap
from aura.domain.windows import CropPlan
from aura.interfaces.models import PRESETS, factory

DEFAULT_TRAIN_POSITIONS: Final[str] = "0.3,0.4,0.5,0.6,0.7"
"""Training crops around the segment centre (DESIGN: `lgbm-c5`)."""

DEFAULT_EVAL_POSITION: Final[float] = 0.5
"""The test windows are centre cuts (DESIGN 5.1)."""

EXIT_USER_ERROR: Final[int] = 2
"""Exit status of a reported error."""


@dataclass(frozen=True)
class Workspace:
    """Folders the commands use, relative to the repository root.

    Attributes:
        raw: Unzipped competition files.
        parquet: Parquet cache.
        runs: Run folders.
        submissions: Submission CSV files.
    """

    raw: Path = Path("data/raw")
    parquet: Path = Path("data/parquet")
    runs: Path = Path("runs")
    submissions: Path = Path("submissions")
    models: Path = Path("models")

    def source(self) -> ParquetSessions:
        """The window source over the parquet cache."""
        return ParquetSessions(self.parquet, self.raw / "sample_submission.csv")

    def run(self, name: str) -> RunStore:
        """The store of run ``name``.

        Raises:
            ConfigError: If ``name`` is empty or not a plain folder name.
        """
        if not name or "/" in name or name.startswith("."):
            raise ConfigError(f"invalid run name {name!r}")
        return RunStore(self.runs / name)

    def submission(self, run: str, decision: str) -> Path:
        """Submission path of a run; non-default decisions get a suffix."""
        return self.submissions / (f"{run}.csv" if decision == "argmax" else f"{run}-{decision}.csv")


def _counts(gestures: Sequence[str]) -> dict[str, int]:
    """Predicted gestures, most frequent first."""
    return dict(Counter(gestures).most_common())


def _int_list(text: str) -> list[int]:
    try:
        return [int(v) for v in text.split(",")]
    except ValueError as error:
        raise ConfigError(f"expected comma-separated integers; got {text!r}") from error


def _weights(text: str | None, n: int) -> np.ndarray:
    """Blend weights normalised to sum to one (equal when ``text`` is ``None``)."""
    if n == 0:
        raise ConfigError("--runs names no run")
    if text is None:
        return np.full(n, 1.0 / n)
    try:
        weights = np.array([float(w) for w in text.split(",")])
    except ValueError as error:
        raise ConfigError(f"--weights must be comma-separated numbers; got {text!r}") from error
    if len(weights) != n or (weights < 0).any() or weights.sum() <= 0:
        raise ConfigError(f"--weights needs {n} non-negative values with a positive sum; got {text!r}")
    return weights / weights.sum()


class Command(ABC):
    """One sub-command: its arguments and its action.

    Attributes:
        name: Sub-command name.
        help: One-line description.
    """

    name: ClassVar[str]
    help: ClassVar[str]

    def __init__(self, workspace: Workspace) -> None:
        self.workspace = workspace

    def register(self, sub: Any) -> None:
        """Add the sub-parser to ``sub`` (an argparse sub-parsers action) and bind it to :meth:`run`."""
        parser = sub.add_parser(self.name, help=self.help, description=self.help)
        self.add_arguments(parser)
        parser.set_defaults(command=self)

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:  # noqa: B027 (optional hook)
        """Declare the command's options (none by default)."""

    @abstractmethod
    def run(self, args: argparse.Namespace) -> None:
        """Execute the command."""


class _ModelCommand(Command, ABC):
    """Shared options of the commands that train a preset."""

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--model", required=True, choices=sorted(PRESETS), help="preset name")
        parser.add_argument(
            "--train-positions", default=DEFAULT_TRAIN_POSITIONS, help="crop positions of the training windows"
        )
        parser.add_argument("--seed", type=int, default=0, help="random seed of the model")
        parser.add_argument("--run", help="run folder name (default: preset name, plus -s<seed> when seeded)")

    @staticmethod
    def run_name(args: argparse.Namespace) -> str:
        """The run folder name."""
        return args.run or args.model + (f"-s{args.seed}" if args.seed else "")


class ConvertCommand(Command):
    """Excel to parquet."""

    name = "convert"
    help = "convert the Excel files to parquet (once)"

    def run(self, args: argparse.Namespace) -> None:
        written = convert_xlsx(self.workspace.raw, self.workspace.parquet)
        print(f"wrote {len(written)} parquet files to {self.workspace.parquet}")


class CvCommand(_ModelCommand):
    """Cross-validate a preset and record the run."""

    name = "cv"
    help = "session-disjoint cross-validation of a preset"

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        super().add_arguments(parser)
        parser.add_argument("--eval-position", type=float, default=DEFAULT_EVAL_POSITION)
        parser.add_argument("--folds", help="comma-separated fold indices for a quick look (no OOF saved)")

    def run(self, args: argparse.Namespace) -> None:
        source = self.workspace.source()
        train = source.train(CropPlan.parse(args.train_positions))
        evaluation = source.train(CropPlan(positions=(args.eval_position,)))
        folds = _int_list(args.folds) if args.folds else None
        start = time.perf_counter()
        cv = cross_validate(factory(args.model, args.seed), train, evaluation, folds)
        store = self.workspace.run(self.run_name(args))
        if cv.complete:
            store.save_oof(OutOfFold(cv.probs, cv.labels, cv.groups, evaluation.ids))
        ran = cv.ran
        balanced = macro_f1(cv.labels[ran], DECISIONS["balanced"](cv.probs[ran], cv.groups[ran]))
        sessions = {g: round(s, 3) for g, s in cv.session_scores().items()}
        meta = store.update_meta(
            model=args.model,
            seed=args.seed,
            train_positions=args.train_positions,
            eval_position=args.eval_position,
            folds=folds or "all",
            n_train_windows=len(train),
            n_eval_windows=int(ran.sum()),
            cv_macro_f1=round(cv.score(), 4),
            cv_macro_f1_balanced=round(balanced, 4),
            fold_macro_f1={k: round(v, 4) for k, v in cv.fold_scores().items()},
            class_f1=cv.class_f1(),
            session_macro_f1=sessions,
            seconds=round(time.perf_counter() - start, 1),
            git=git_sha(),
        )
        keys = ("model", "cv_macro_f1", "cv_macro_f1_balanced", "fold_macro_f1", "class_f1", "seconds")
        print(json.dumps({k: meta[k] for k in keys}, indent=1))
        print("weakest sessions:", sorted(sessions.items(), key=lambda kv: kv[1])[:5])


class SubmitCommand(_ModelCommand):
    """Fit on every session and write the submission."""

    name = "submit"
    help = "fit a preset on every session and write a submission"

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        super().add_arguments(parser)
        parser.add_argument(
            "--decision", choices=sorted(SUBMIT_DECISIONS), default="argmax", help="allowed decision rule"
        )

    def run(self, args: argparse.Namespace) -> None:
        source = self.workspace.source()
        train = source.train(CropPlan.parse(args.train_positions))
        test = source.test()
        name = self.run_name(args)
        probs = fit_and_predict(factory(args.model, args.seed), train, test)
        store = self.workspace.run(name)
        store.save_test(probs)
        path = self.workspace.submission(name, args.decision)
        gestures = write_submission(CsvSubmission(path), test, SUBMIT_DECISIONS[args.decision](probs, test.groups))
        store.update_meta(
            model=args.model,
            seed=args.seed,
            submit_train_positions=args.train_positions,
            decision=args.decision,
            submission=str(path),
            test_counts=_counts(gestures),
            git_submit=git_sha(),
        )
        print(f"wrote {path}; predicted counts {_counts(gestures)}")


class BlendCommand(Command):
    """Average several runs' probabilities."""

    name = "blend"
    help = "average the probabilities of several runs"

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--runs", required=True, help="comma-separated run names")
        parser.add_argument("--weights", help="comma-separated weights (default: equal)")
        parser.add_argument("--out", help="save the blend as a run and, if every run has test.npy, a submission")
        parser.add_argument(
            "--decision", choices=sorted(SUBMIT_DECISIONS), default="argmax", help="allowed decision rule"
        )

    def run(self, args: argparse.Namespace) -> None:
        names = [n for n in args.runs.split(",") if n]
        weights = _weights(args.weights, len(names))
        stores = [self.workspace.run(n) for n in names]
        oofs = [s.load_oof() for s in stores]
        for store, oof in zip(stores[1:], oofs[1:], strict=True):
            if not oof.same_windows(oofs[0]):
                raise RunError(f"{store.name} and {stores[0].name} were evaluated on different windows")
        probs = np.sum([w * o.probs for w, o in zip(weights, oofs, strict=True)], axis=0)
        labels, groups = oofs[0].labels, oofs[0].groups
        for store, oof in zip(stores, oofs, strict=True):
            print(f"{store.name}: {macro_f1(labels, oof.probs.argmax(1)):.4f}")
        score = macro_f1(labels, probs.argmax(1))
        balanced = macro_f1(labels, DECISIONS["balanced"](probs, groups))
        print(f"blend: {score:.4f} (balanced {balanced:.4f})")
        if not args.out:
            return
        out = self.workspace.run(args.out)
        out.save_oof(OutOfFold(probs, labels, groups, oofs[0].ids))
        meta: dict[str, Any] = {
            "blend_of": names,
            "weights": weights.round(4).tolist(),
            "cv_macro_f1": round(score, 4),
            "cv_macro_f1_balanced": round(balanced, 4),
            "git": git_sha(),
        }
        if all(s.has_test() for s in stores):
            test_probs = np.sum([w * s.load_test() for w, s in zip(weights, stores, strict=True)], axis=0)
            out.save_test(test_probs)
            test = self.workspace.source().test()
            path = self.workspace.submission(args.out, args.decision)
            gestures = write_submission(
                CsvSubmission(path), test, SUBMIT_DECISIONS[args.decision](test_probs, test.groups)
            )
            meta |= {"decision": args.decision, "submission": str(path), "test_counts": _counts(gestures)}
            print(f"wrote {path}; predicted counts {_counts(gestures)}")
        out.update_meta(**meta)


class CompareCommand(Command):
    """Paired bootstrap of two runs (new minus base)."""

    name = "compare"
    help = "paired bootstrap of two runs (new minus base): the adoption rule"

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--base", required=True)
        parser.add_argument("--new", required=True)
        parser.add_argument("--decision", choices=sorted(DECISIONS), default="argmax")

    def run(self, args: argparse.Namespace) -> None:
        base = self.workspace.run(args.base).load_oof()
        new = self.workspace.run(args.new).load_oof()
        if not base.same_windows(new):
            raise RunError("runs were evaluated on different windows (eval position or folds differ)")
        decide = DECISIONS[args.decision]
        base_codes, new_codes = decide(base.probs, base.groups), decide(new.probs, new.groups)
        result = paired_bootstrap(base.labels, base_codes, new_codes, base.groups)
        losing = int((result.group_gains < 0).sum())
        print(
            f"{args.new} - {args.base}: gain {result.gain:+.4f}, 95% CI [{result.low:+.4f}, {result.high:+.4f}], "
            f"sessions losing {losing}/{len(result.group_gains)}, adopt={result.adopt}"
        )
        print("predicted counts base", _counts(decode(base_codes)), "new", _counts(decode(new_codes)))


class TrainCommand(_ModelCommand):
    """Fit a LightGBM preset on every session and save its weights."""

    name = "train"
    help = "fit a LightGBM preset on every session and save it to models/<run>/"

    def run(self, args: argparse.Namespace) -> None:
        from aura.adapters.lgbm import LgbmClassifier

        model = factory(args.model, args.seed)()
        if not isinstance(model, LgbmClassifier):
            raise ConfigError(f"{args.model} is not a LightGBM preset; only those can be saved")
        start = time.perf_counter()
        model.fit(self.workspace.source().train(CropPlan.parse(args.train_positions)))
        folder = self.workspace.models / self.run_name(args)
        model.save(folder)
        print(f"saved {args.model} to {folder} in {time.perf_counter() - start:.0f} s")


class PredictCommand(Command):
    """Write a submission from a saved model."""

    name = "predict"
    help = "load a saved model and write the submission"

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--model-dir", required=True, type=Path, help="folder written by `train`")
        parser.add_argument("--out", type=Path, help="submission path (default: submissions/<folder>-saved.csv)")

    def run(self, args: argparse.Namespace) -> None:
        from aura.adapters.lgbm import LgbmClassifier

        model = LgbmClassifier.load(args.model_dir)
        test = self.workspace.source().test()
        start = time.perf_counter()
        probs = model.predict_proba(test)
        path = args.out or self.workspace.submissions / f"{args.model_dir.name}-saved.csv"
        gestures = write_submission(CsvSubmission(path), test, SUBMIT_DECISIONS["argmax"](probs, test.groups))
        seconds = time.perf_counter() - start
        print(f"wrote {path} ({seconds:.1f} s for {len(test)} windows); predicted counts {_counts(gestures)}")


COMMANDS: Final[tuple[type[Command], ...]] = (
    ConvertCommand,
    CvCommand,
    SubmitCommand,
    BlendCommand,
    CompareCommand,
    TrainCommand,
    PredictCommand,
)
"""Every sub-command, in ``--help`` order."""


def build_parser(workspace: Workspace) -> argparse.ArgumentParser:
    """The argument parser with every command registered."""
    parser = argparse.ArgumentParser(
        prog="aura", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="name", required=True)
    for command in COMMANDS:
        command(workspace).register(sub)
    return parser


def main(argv: list[str] | None = None, workspace: Workspace | None = None) -> int:
    """Run one command and return the process exit status.

    Args:
        argv: Arguments (default: ``sys.argv[1:]``).
        workspace: Folders (default: the repository layout).

    Returns:
        0 on success, 2 on a reported error (bad option, missing file, inconsistent run).
    """
    args = build_parser(workspace or Workspace()).parse_args(argv)
    try:
        args.command.run(args)
    except (AuraError, FileNotFoundError) as error:
        print(f"aura {args.name}: error: {error}", file=sys.stderr)
        return EXIT_USER_ERROR
    return 0
