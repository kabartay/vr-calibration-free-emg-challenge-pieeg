import numpy as np
import pytest

from aura.domain.windows import CropPlan, Window, WindowSet, centred, crop_segment, resample


def _t(seconds: float, rate: float = 200.0) -> np.ndarray:
    return np.arange(0, seconds, 1 / rate)


def test_crop_start_and_end_of_a_gesture_segment():
    t = _t(3.0)
    start, end = crop_segment(t, CropPlan(positions=(0.0, 1.0)))
    assert start.start == 0 and t[start.stop - 1] < 1.4 <= t[start.stop]
    assert end.stop >= len(t) - 1
    assert t[end.stop - 1] - t[end.start] < 1.4


def test_short_rest_segments_are_skipped():
    assert crop_segment(_t(0.75), CropPlan()) == []
    assert len(crop_segment(_t(1.3), CropPlan())) == 1


def test_window_never_reaches_1_4_seconds():
    for crop in crop_segment(_t(3.0), CropPlan(positions=(0.0, 0.5, 1.0))):
        span = _t(3.0)[crop.start : crop.stop]
        assert span[-1] - span[0] < 1.4


def test_plan_rejects_positions_outside_unit_interval():
    with pytest.raises(ValueError):
        CropPlan(positions=(1.5,))


def test_centred_matches_test_preprocessing():
    rng = np.random.default_rng(0)
    w = centred(Window(rng.normal(5, 1, (50, 8)), rng.normal(-1, 1, (50, 6)), np.linspace(3, 4, 50)))
    assert np.allclose(w.emg.mean(0), 0) and np.allclose(w.imu.mean(0), 0) and w.t[0] == 0
    again = centred(w)
    assert np.allclose(again.emg, w.emg)


def test_resample_keeps_endpoints():
    x = np.arange(10, dtype=float)[:, None].repeat(2, 1)
    y = resample(x, 19)
    assert y.shape == (19, 2) and y[0, 0] == 0 and y[-1, 0] == 9 and y[1, 0] == pytest.approx(0.5)


def test_subset_by_mask_and_index():
    ws = WindowSet(windows=[None] * 4, ids=list("abcd"), groups=np.arange(4), labels=np.arange(4),
                   segments=np.arange(4), positions=np.zeros(4))  # fmt: skip
    assert ws.subset(np.array([True, False, True, False])).ids == ["a", "c"]
    assert ws.subset(np.array([3])).labels.tolist() == [3]


def test_rotation_rolls_emg_only():
    from aura.domain.windows import with_emg_rotation

    w = Window(np.tile(np.arange(8.0), (5, 1)), np.ones((5, 6)), np.arange(5.0))
    r = with_emg_rotation(w, 1)
    assert r.emg[0].tolist() == [7, 0, 1, 2, 3, 4, 5, 6] and np.array_equal(r.imu, w.imu)
