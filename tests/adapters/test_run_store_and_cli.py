"""Run store, feature cache, LightGBM guard and CLI error handling (no competition data needed)."""

import gc

import numpy as np
import pytest

from aura.adapters.lgbm import FeatureCache, LgbmClassifier
from aura.adapters.run_store import OutOfFold, RunStore
from aura.domain.errors import NotFittedError, RunError
from aura.domain.features import FeatureConfig
from aura.domain.windows import Window, WindowSet
from aura.interfaces.cli import Workspace, main


def _oof(ids, seed=0):
    rng = np.random.default_rng(seed)
    n = len(ids)
    return OutOfFold(rng.dirichlet(np.ones(6), n), rng.integers(0, 6, n), np.repeat([1, 2], n // 2), ids)


def _window(seed=0):
    rng = np.random.default_rng(seed)
    return Window(rng.normal(size=(60, 8)), rng.normal(size=(60, 6)), np.linspace(0, 1.3, 60))


def test_run_store_round_trip_and_missing(tmp_path):
    store = RunStore(tmp_path / "r")
    with pytest.raises(RunError):
        store.load_oof()
    oof = _oof(["a", "b", "c", "d"])
    store.save_oof(oof)
    back = store.load_oof()
    assert back.same_windows(oof) and np.allclose(back.probs, oof.probs, atol=1e-6)
    with pytest.raises(RunError):
        store.load_test()
    assert store.update_meta(x=1) == {"x": 1} and store.update_meta(y=2) == {"x": 1, "y": 2}


def test_feature_cache_reuses_and_releases():
    cache = FeatureCache()
    config = FeatureConfig()
    w = _window()
    first = cache.matrix([w], config)
    assert cache.matrix([w], config) is not None and len(cache) == 1
    assert np.array_equal(first, cache.matrix([w], config))
    del w
    gc.collect()
    assert len(cache) == 0


def test_lgbm_predict_before_fit():
    ws = WindowSet(windows=[_window()], ids=["a"], groups=np.array([1]))
    with pytest.raises(NotFittedError):
        LgbmClassifier().predict_proba(ws)


def test_cli_reports_errors_with_exit_status_2(tmp_path, capsys):
    workspace = Workspace(raw=tmp_path / "raw", parquet=tmp_path / "pq", runs=tmp_path / "runs")
    assert main(["compare", "--base", "a", "--new", "b"], workspace) == 2
    assert "no complete out-of-fold record" in capsys.readouterr().err
    RunStore(workspace.runs / "a").save_oof(_oof(["a", "b"]))
    RunStore(workspace.runs / "b").save_oof(_oof(["x", "y"]))
    assert main(["compare", "--base", "a", "--new", "b"], workspace) == 2
    assert main(["blend", "--runs", "a", "--weights", "1,2"], workspace) == 2
    assert main(["convert"], workspace) == 2


def test_cli_compare_and_blend_succeed(tmp_path, capsys):
    workspace = Workspace(runs=tmp_path / "runs")
    ids = [f"w{i}" for i in range(40)]
    base, new = _oof(ids, 0), _oof(ids, 1)
    new = OutOfFold(new.probs, base.labels, base.groups, ids)
    RunStore(workspace.runs / "a").save_oof(base)
    RunStore(workspace.runs / "b").save_oof(new)
    assert main(["compare", "--base", "a", "--new", "b"], workspace) == 0
    assert main(["blend", "--runs", "a,b", "--out", "ab"], workspace) == 0
    assert RunStore(workspace.runs / "ab").has_oof()
    assert "blend:" in capsys.readouterr().out


def test_cli_refuses_prohibited_balanced_decision_for_submissions(tmp_path):
    with pytest.raises(SystemExit):
        main(["submit", "--model", "lgbm", "--decision", "balanced"], Workspace(runs=tmp_path))


def test_gain_augmenter_is_deterministic_and_reuses_copies():
    from aura.adapters.lgbm import GainAugmenter

    ws = WindowSet(windows=[_window(0), _window(1)], ids=["a", "b"], groups=np.array([1, 2]), labels=np.array([0, 1]))
    aug = GainAugmenter(copies=2, jitter=0.3)
    first, second = aug.augment(ws), aug.augment(ws)
    assert len(first) == 6 and first.labels.tolist() == [0, 1, 0, 1, 0, 1]
    assert first.windows[2] is second.windows[2]
    other = GainAugmenter(copies=2, jitter=0.3).augment(ws)
    assert np.allclose(other.windows[3].emg, first.windows[3].emg)
    ratio = first.windows[2].emg / ws.windows[0].emg
    assert np.allclose(ratio, ratio[0]) and np.allclose(first.windows[2].imu, ws.windows[0].imu)


def test_lgbm_save_load_round_trip_and_single_window_predictor(tmp_path):
    from aura.adapters.lgbm import LgbmClassifier, LgbmConfig
    from aura.application.predictor import GesturePredictor
    from aura.domain.features import FeatureConfig

    windows = [_window(i) for i in range(30)]
    ws = WindowSet(windows=windows, ids=[str(i) for i in range(30)], groups=np.arange(30) % 3, labels=np.arange(30) % 6)
    model = LgbmClassifier(LgbmConfig(features=FeatureConfig(emg_cov=True), rounds=5, n_seeds=2, gain_copies=1), "t")
    model.fit(ws)
    model.save(tmp_path / "m")
    loaded = LgbmClassifier.load(tmp_path / "m")
    assert loaded.config == model.config
    assert np.allclose(loaded.predict_proba(ws), model.predict_proba(ws))
    w = windows[0]
    pred = GesturePredictor(loaded).predict(w.emg + 1e5, w.imu + 3.0)
    assert pred.gesture in pred.probabilities and abs(sum(pred.probabilities.values()) - 1) < 1e-4
    plain = GesturePredictor(loaded).predict(w.emg, w.imu)
    assert plain.gesture == pred.gesture
    assert np.allclose(list(plain.probabilities.values()), list(pred.probabilities.values()), atol=1e-4)
    with pytest.raises(FileNotFoundError):
        LgbmClassifier.load(tmp_path / "missing")


def test_aux_stack_fits_saves_and_loads(tmp_path):
    from aura.adapters.lgbm import LgbmClassifier, LgbmConfig
    from aura.domain.features import FeatureConfig

    rng = np.random.default_rng(3)
    windows = [_window(i) for i in range(48)]
    ws = WindowSet(
        windows=windows, ids=[str(i) for i in range(48)], groups=np.arange(48) % 8, labels=np.arange(48) % 6,
        aux=rng.random((48, 8)),
    )  # fmt: skip
    cfg = LgbmConfig(features=FeatureConfig(emg_cov=True), rounds=5, aux_stack=True, gain_copies=1)
    model = LgbmClassifier(cfg, "aux")
    model.fit(ws)
    assert len(model.aux_models) == 8
    model.save(tmp_path / "m")
    loaded = LgbmClassifier.load(tmp_path / "m")
    test = WindowSet(windows=windows[:5], ids=list("abcde"), groups=np.zeros(5, dtype=int))
    assert np.allclose(loaded.predict_proba(test), model.predict_proba(test))


def test_test_time_gain_averaging_is_deterministic_and_saved(tmp_path):
    from dataclasses import replace

    from aura.adapters.lgbm import LgbmClassifier, LgbmConfig

    windows = [_window(i) for i in range(30)]
    ws = WindowSet(windows=windows, ids=[str(i) for i in range(30)], groups=np.arange(30) % 3, labels=np.arange(30) % 6)
    cfg = LgbmConfig(features=FeatureConfig(emg_cov=True), rounds=5, tta_copies=3)
    cfg.params = {**cfg.params, "min_data_in_leaf": 2}
    model = LgbmClassifier(cfg, "tta")
    model.fit(ws)
    probs = model.predict_proba(ws)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert np.allclose(probs, model.predict_proba(ws))
    plain = LgbmClassifier(replace(cfg, tta_copies=0), "plain")
    plain.boosters = model.boosters
    assert not np.allclose(probs, plain.predict_proba(ws))
    model.save(tmp_path / "m")
    loaded = LgbmClassifier.load(tmp_path / "m")
    assert loaded.config.tta_copies == 3
    assert np.allclose(loaded.predict_proba(ws), probs)
