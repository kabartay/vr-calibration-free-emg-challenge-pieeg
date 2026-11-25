"""Invariants the domain enforces with typed errors."""

import numpy as np
import pytest

from aura.domain.decision import balanced, sinkhorn
from aura.domain.errors import AuraError, ConfigError, DataError
from aura.domain.features import FeatureConfig, standardise_within_groups
from aura.domain.labels import decode, encode
from aura.domain.metric import macro_f1
from aura.domain.windows import CropPlan, Window, WindowSet, resample


def _w(n: int = 10) -> Window:
    return Window(np.zeros((n, 8)), np.zeros((n, 6)), np.arange(n, dtype=float))


def test_every_deliberate_error_is_an_aura_error():
    assert issubclass(ConfigError, AuraError) and issubclass(DataError, ValueError)


@pytest.mark.parametrize(
    "emg,imu,t",
    [((10, 7), (10, 6), (10,)), ((10, 8), (9, 6), (10,)), ((10, 8), (10, 6), (9,)), ((0, 8), (0, 6), (0,))],
)
def test_window_rejects_bad_shapes(emg, imu, t):
    with pytest.raises(DataError):
        Window(np.zeros(emg), np.zeros(imu), np.zeros(t))


def test_windows_hash_by_identity():
    a, b = _w(), _w()
    assert a != b and len({a, b}) == 2


def test_window_set_rejects_misaligned_fields():
    with pytest.raises(DataError):
        WindowSet(windows=[_w(), _w()], ids=["a"], groups=np.array([1, 1]))
    with pytest.raises(DataError):
        WindowSet(windows=[_w()], ids=["a"], groups=np.array([1])).require_labels()


def test_crop_plan_parse():
    assert CropPlan.parse("0.3,0.7").positions == (0.3, 0.7)
    for text in ("a,b", "1.5", ""):
        with pytest.raises(ConfigError):
            CropPlan.parse(text)


def test_label_codes_are_checked():
    with pytest.raises(DataError):
        encode(["rest", "wave"])
    with pytest.raises(DataError):
        decode([0, 6])
    with pytest.raises(DataError):
        macro_f1(np.array([0, 1]), np.array([0]))


def test_config_and_decision_checks():
    with pytest.raises(ConfigError):
        FeatureConfig(emg_amplitude=False, emg_pattern=False, emg_time=False, imu=False)
    with pytest.raises(ConfigError):
        sinkhorn(np.ones((3, 6)) / 6, np.ones(6) / 6, temperature=0)
    with pytest.raises(DataError):
        balanced(np.ones((3, 5)), np.zeros(3))
    with pytest.raises(DataError):
        standardise_within_groups(np.ones((3, 2)), np.zeros(2))
    with pytest.raises(ConfigError):
        resample(np.ones((3, 2)), 1)
