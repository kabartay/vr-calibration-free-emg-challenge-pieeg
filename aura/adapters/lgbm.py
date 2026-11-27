"""LightGBM on the hand-crafted window features.

Contents:
    LgbmConfig: Booster, bagging, augmentation and preprocessing settings.
    GainAugmenter: Deterministic per-channel gain copies of windows (training and test-time).
    LgbmClassifier: The :class:`aura.application.ports.Classifier`, with ``save`` and ``load``.
"""

from __future__ import annotations

import json
import weakref
import zlib
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Final

import lightgbm as lgb
import numpy as np

from aura.adapters.feature_cache import SHARED_CACHE, FeatureCache
from aura.domain.alignment import recentred_log_vectors
from aura.domain.errors import ConfigError, DataError, NotFittedError
from aura.domain.features import FeatureConfig, session_robust_columns, standardise_within_groups
from aura.domain.labels import N_CLASSES
from aura.domain.windows import AUX_COLUMNS, EMG_CHANNELS, Window, WindowSet, with_emg_gains, with_emg_rotation


def _default_params() -> dict[str, Any]:
    return {
        "objective": "multiclass",
        "num_class": N_CLASSES,
        "learning_rate": 0.03,
        "num_leaves": 15,
        "min_data_in_leaf": 20,
        "feature_fraction": 0.5,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "num_threads": 4,
        "verbose": -1,
        "seed": 0,
    }


@dataclass
class LgbmConfig:
    """Booster and preprocessing settings.

    Attributes:
        features: Feature groups.
        group_standardise: Z-score features within each session / test file (whole-recording
            statistics; an experiment arm, see :func:`standardise_within_groups`).
        balanced: Weight classes inversely to their frequency, so the arg-max suits macro F1.
        params: LightGBM parameters (``num_threads`` 4: the machine is shared).
        rounds: Boosting rounds.
        n_seeds: Boosters trained with seeds ``seed .. seed + n_seeds - 1`` and averaged. One booster's
            CV score moves by about 0.01 between seeds (DESIGN 5.10), so 3 makes comparisons steadier.
        gain_copies: Extra copies of every training window with random per-channel EMG gains.
        gain_jitter: Standard deviation of the log gain (0.3: most gains within x0.55-1.8).
        rotations: Extra copies of every training window with the EMG channels rotated by each shift.
        drop_session_features: Fraction of feature columns to drop, the most session-dependent first
            (:func:`session_robust_columns`, computed on the training data inside ``fit``).
        aux_stack: Learn the camera hand-tracking values (:data:`AUX_COLUMNS`) from the features with
            LightGBM regressors (out-of-session predictions in training) and give the classifier the
            predicted values as 8 extra features. Test-time inputs stay EMG/IMU only.
        recentre_cov: Replace the covariance features by covariances recentred on each recording's mean
            (:mod:`aura.domain.alignment`; per-file statistics, cannot run on a single live window).
        tta_copies: At prediction, also score this many per-channel gain copies of each window
            (``gain_jitter``, seeded by window id) and average the probabilities. Per window, so live-capable.

    Raises:
        ConfigError: If a count is not positive or ``gain_jitter`` is negative.
    """

    features: FeatureConfig = field(default_factory=FeatureConfig)
    group_standardise: bool = False
    balanced: bool = True
    params: dict[str, Any] = field(default_factory=_default_params)
    rounds: int = 400
    n_seeds: int = 1
    gain_copies: int = 0
    gain_jitter: float = 0.3
    rotations: tuple[int, ...] = ()
    recentre_cov: bool = False
    aux_stack: bool = False
    drop_session_features: float = 0.0
    tta_copies: int = 0

    def __post_init__(self) -> None:
        if self.tta_copies < 0:
            raise ConfigError(f"tta_copies must be >= 0; got {self.tta_copies}")
        if self.rounds < 1 or self.n_seeds < 1 or self.gain_copies < 0 or self.gain_jitter < 0:
            raise ConfigError(
                f"rounds and n_seeds must be >= 1, gain_copies >= 0, gain_jitter >= 0; got {self.rounds}, "
                f"{self.n_seeds}, {self.gain_copies}, {self.gain_jitter}"
            )


class GainAugmenter:
    """Per-channel gain copies (and optional channel rotations) of training windows.

    Copies are identical across folds and processes.

    The gains of a window depend only on its id and the copy index (CRC32 seed), and the copies are kept
    per original window (weak keys), so every fold reuses the same copy objects and their cached features.

    Args:
        copies: Copies per window.
        jitter: Standard deviation of the log gain.
    """

    def __init__(self, copies: int, jitter: float, rotations: tuple[int, ...] = ()) -> None:
        self.copies = copies
        self.jitter = jitter
        self.rotations = rotations
        self._store: weakref.WeakKeyDictionary[Window, list[Window]] = weakref.WeakKeyDictionary()
        self._rotated: weakref.WeakKeyDictionary[Window, dict[int, Window]] = weakref.WeakKeyDictionary()

    def augment(self, train: WindowSet) -> WindowSet:
        """``train`` followed by its gain copies, then its rotated copies (labels and groups repeated)."""
        if self.copies == 0 and not self.rotations:
            return train
        labels = train.require_labels()
        windows, ids, groups, ys = list(train.windows), list(train.ids), [train.groups], [labels]
        aux = [train.aux] if train.aux.size else []
        for k in range(self.copies):
            for w, wid in zip(train.windows, train.ids, strict=True):
                windows.append(self._copy(w, wid, k))
                ids.append(f"{wid}#g{k}")
            groups.append(train.groups)
            ys.append(labels)
            if aux:
                aux.append(train.aux)
        for shift in self.rotations:
            for w, wid in zip(train.windows, train.ids, strict=True):
                rotated = self._rotated.setdefault(w, {})
                if shift not in rotated:
                    rotated[shift] = with_emg_rotation(w, shift)
                windows.append(rotated[shift])
                ids.append(f"{wid}#r{shift}")
            groups.append(train.groups)
            ys.append(labels)
            if aux:
                aux.append(train.aux)
        return WindowSet(
            windows=windows,
            ids=ids,
            groups=np.concatenate(groups),
            labels=np.concatenate(ys),
            aux=np.concatenate(aux) if aux else np.empty((0, train.aux.shape[1])),
        )

    def gain_copy(self, windows: WindowSet, k: int, namespace: str = "") -> WindowSet:
        """Copy ``k`` of every window (gains seeded by ``namespace + id``), with bookkeeping unchanged.

        Unlike :meth:`augment` it needs no labels, so it serves test-time averaging.
        """
        return WindowSet(
            windows=[
                self._copy(w, f"{namespace}{wid}", k) for w, wid in zip(windows.windows, windows.ids, strict=True)
            ],
            ids=list(windows.ids),
            groups=windows.groups,
            labels=windows.labels,
        )

    def _copy(self, window: Window, window_id: str, k: int) -> Window:
        copies = self._store.setdefault(window, [])
        while len(copies) <= k:
            rng = np.random.default_rng(zlib.crc32(f"{window_id}#{len(copies)}".encode()))
            gains = np.exp(rng.normal(0.0, self.jitter, len(EMG_CHANNELS)))
            copies.append(with_emg_gains(window, gains))
        return copies[k]


_AUGMENTERS: dict[tuple[int, float, tuple[int, ...]], GainAugmenter] = {}


def _augmenter(copies: int, jitter: float, rotations: tuple[int, ...]) -> GainAugmenter:
    """Process-wide augmenter per setting, so folds share copies."""
    key = (copies, jitter, rotations)
    return _AUGMENTERS.setdefault(key, GainAugmenter(copies, jitter, rotations))


_TTA_AUGMENTERS: dict[float, GainAugmenter] = {}


def _tta_augmenter(jitter: float) -> GainAugmenter:
    """Process-wide test-time augmenter per jitter (copies and their features are cached)."""
    return _TTA_AUGMENTERS.setdefault(jitter, GainAugmenter(0, jitter))


BUNDLE_VERSION: Final[int] = 1

AUX_PARAMS: Final[dict[str, Any]] = {
    "objective": "regression",
    "learning_rate": 0.05,
    "num_leaves": 15,
    "min_data_in_leaf": 20,
    "feature_fraction": 0.5,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "num_threads": 4,
    "verbose": -1,
    "seed": 0,
}
AUX_ROUNDS: Final[int] = 200
AUX_INNER_FOLDS: Final[int] = 4


def _fit_aux(x: np.ndarray, aux: np.ndarray) -> list[lgb.Booster]:
    """One regressor per auxiliary target."""
    return [
        lgb.train(AUX_PARAMS, lgb.Dataset(x, label=aux[:, j]), num_boost_round=AUX_ROUNDS) for j in range(aux.shape[1])
    ]


def _predict_aux(models: list[lgb.Booster], x: np.ndarray) -> np.ndarray:
    return np.column_stack([m.predict(x) for m in models])


def out_of_session_aux(x: np.ndarray, aux: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Auxiliary predictions for training rows from regressors that never saw their session.

    Sessions are split into :data:`AUX_INNER_FOLDS` folds by a fixed permutation; the classifier then
    trains on predictions of the same quality as at test time.
    """
    sessions = np.unique(groups)
    fold_of_session = dict(
        zip(np.random.default_rng(7).permutation(sessions), np.arange(len(sessions)) % AUX_INNER_FOLDS, strict=True)
    )
    fold = np.array([fold_of_session[g] for g in groups])
    out = np.zeros_like(aux)
    for k in range(AUX_INNER_FOLDS):
        held = fold == k
        if held.any() and (~held).any():
            out[held] = _predict_aux(_fit_aux(x[~held], aux[~held]), x[held])
    return out


"""Format version of a saved model folder (``config.json`` + ``booster_<i>.txt``)."""


def config_to_json(config: LgbmConfig) -> dict[str, Any]:
    """JSON-ready form of a config (tuples become lists)."""
    return asdict(config)


def config_from_json(data: dict[str, Any]) -> LgbmConfig:
    """Rebuild a config saved by :func:`config_to_json`.

    Raises:
        ConfigError: If a field is unknown or invalid.
    """
    try:
        features = FeatureConfig(**data["features"])
        return LgbmConfig(**{**data, "features": features, "rotations": tuple(data.get("rotations", ()))})
    except (KeyError, TypeError) as error:
        raise ConfigError(f"invalid saved LightGBM config: {error}") from error


class LgbmClassifier:
    """:class:`aura.application.ports.Classifier` with LightGBM over :mod:`aura.domain.features`.

    Args:
        config: Settings; defaults to :class:`LgbmConfig`.
        name: Preset name.
        cache: Feature cache; defaults to the process-wide :data:`SHARED_CACHE`.
    """

    def __init__(self, config: LgbmConfig | None = None, name: str = "lgbm", cache: FeatureCache | None = None) -> None:
        self.config = config or LgbmConfig()
        self.name = name
        self.cache = cache or SHARED_CACHE
        self.boosters: list[lgb.Booster] = []
        self.aux_models: list[lgb.Booster] = []
        self.keep: np.ndarray | None = None

    def __repr__(self) -> str:
        return f"LgbmClassifier(name={self.name!r}, boosters={len(self.boosters)})"

    def _matrix(self, windows: WindowSet) -> np.ndarray:
        features = self.config.features
        if self.config.recentre_cov:
            plain = replace(features, emg_cov=False, emg_cov_bands=False)
            covs = self.cache.covariances(windows.windows, features)
            x = np.hstack([self.cache.matrix(windows.windows, plain), recentred_log_vectors(covs, windows.groups)])
        else:
            x = self.cache.matrix(windows.windows, features)
        return standardise_within_groups(x, windows.groups) if self.config.group_standardise else x

    def fit(self, train: WindowSet) -> None:
        """Train the booster on ``train``.

        Raises:
            DataError: If ``train`` is unlabelled or empty.
        """
        cfg = self.config
        train = _augmenter(cfg.gain_copies, cfg.gain_jitter, cfg.rotations).augment(train)
        y = train.require_labels()
        x = self._matrix(train)
        if cfg.drop_session_features > 0:
            self.keep = session_robust_columns(x, y, train.groups, cfg.drop_session_features)
            x = x[:, self.keep]
        if cfg.aux_stack:
            if not train.aux.size:
                raise DataError("aux_stack needs the hand-tracking targets of the training windows")
            self.aux_models = _fit_aux(x, train.aux)
            x = np.hstack([x, out_of_session_aux(x, train.aux, train.groups)])
        weight = None
        if cfg.balanced:
            counts = np.bincount(y, minlength=N_CLASSES).astype(float)
            weight = (len(y) / (N_CLASSES * np.maximum(counts, 1)))[y]
        data = lgb.Dataset(x, label=y, weight=weight, free_raw_data=False)
        base_seed = int(cfg.params.get("seed", 0))
        self.boosters = [
            lgb.train({**cfg.params, "seed": base_seed + i}, data, num_boost_round=cfg.rounds)
            for i in range(cfg.n_seeds)
        ]

    def predict_proba(self, windows: WindowSet) -> np.ndarray:
        """Class probabilities, ``(n, 6)``.

        Raises:
            NotFittedError: If called before :meth:`fit`.
        """
        if not self.boosters:
            raise NotFittedError(f"{self.name}: call fit() before predict_proba()")
        probs = self._predict_once(windows)
        if self.config.tta_copies:
            tta = _tta_augmenter(self.config.gain_jitter)
            for k in range(self.config.tta_copies):
                probs = probs + self._predict_once(tta.gain_copy(windows, k, namespace="tta:"))
            probs = probs / (self.config.tta_copies + 1)
        return probs

    def _predict_once(self, windows: WindowSet) -> np.ndarray:
        """Mean booster probabilities for the windows as given."""
        x = self._matrix(windows)
        if self.keep is not None:
            x = x[:, self.keep]
        if self.config.aux_stack:
            x = np.hstack([x, _predict_aux(self.aux_models, x)])
        return np.mean([np.asarray(b.predict(x)) for b in self.boosters], axis=0)

    def save(self, folder: Path) -> None:
        """Write ``config.json`` and one ``booster_<i>.txt`` per booster to ``folder``.

        Raises:
            NotFittedError: If the model is not fitted.
        """
        if not self.boosters:
            raise NotFittedError(f"{self.name}: nothing to save; call fit() first")
        folder.mkdir(parents=True, exist_ok=True)
        meta = {
            "version": BUNDLE_VERSION,
            "name": self.name,
            "config": config_to_json(self.config),
            "keep": None if self.keep is None else self.keep.tolist(),
        }
        (folder / "config.json").write_text(json.dumps(meta, indent=2) + "\n")
        for i, booster in enumerate(self.boosters):
            booster.save_model(str(folder / f"booster_{i}.txt"))
        for j, model in enumerate(self.aux_models):
            model.save_model(str(folder / f"aux_{j}.txt"))

    @classmethod
    def load(cls, folder: Path, cache: FeatureCache | None = None) -> LgbmClassifier:
        """Load a model written by :meth:`save`.

        Raises:
            FileNotFoundError: If ``folder`` has no ``config.json``.
            DataError: If the version or the number of boosters does not match.
        """
        path = folder / "config.json"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; train a model with `python -m aura train` first")
        meta = json.loads(path.read_text())
        if meta.get("version") != BUNDLE_VERSION:
            raise DataError(f"{folder}: model format {meta.get('version')}, expected {BUNDLE_VERSION}")
        config = config_from_json(meta["config"])
        files = sorted(folder.glob("booster_*.txt"), key=lambda f: int(f.stem.split("_")[1]))
        if len(files) != config.n_seeds:
            raise DataError(f"{folder}: {len(files)} booster files for n_seeds={config.n_seeds}")
        model = cls(config, meta["name"], cache)
        model.boosters = [lgb.Booster(model_file=str(f)) for f in files]
        if meta.get("keep") is not None:
            model.keep = np.array(meta["keep"], dtype=np.int64)
        if config.aux_stack:
            aux_files = sorted(folder.glob("aux_*.txt"), key=lambda f: int(f.stem.split("_")[1]))
            if len(aux_files) != len(AUX_COLUMNS):
                raise DataError(f"{folder}: {len(aux_files)} auxiliary models, expected {len(AUX_COLUMNS)}")
            model.aux_models = [lgb.Booster(model_file=str(f)) for f in aux_files]
        return model
