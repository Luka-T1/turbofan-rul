import numpy as np
import pytest

from turbofan_rul.preprocess import (
    RUL_CAP,
    Normalizer,
    build_test_windows,
    build_train_windows,
    cap_rul,
    compute_rul,
    extract_features,
    make_windows,
    select_sensor_columns,
    summarize_windows,
)


def test_rul_cap_is_piecewise_linear():
    rul = compute_rul(np.arange(1, 301))  # 299 .. 0
    capped = cap_rul(rul)
    assert RUL_CAP == 125
    assert capped.max() == 125
    assert capped.min() == 0
    # plateau at 125, then a slope of exactly -1 per cycle down to 0
    assert np.all(capped[: 300 - 126] == 125)
    assert np.all(np.diff(capped[300 - 126 :]) == -1)


def test_cap_rul_leaves_small_values_untouched():
    assert np.array_equal(cap_rul(np.array([0, 10, 124.5])), [0, 10, 124.5])


def test_compute_rul_ends_at_zero():
    assert compute_rul(np.array([1, 2, 3, 4]))[-1] == 0


def test_make_windows_shape_and_content():
    f = np.arange(20, dtype=float).reshape(10, 2)
    x, y = make_windows(f, window=4, targets=np.arange(10))
    assert x.shape == (7, 4, 2)  # T - W + 1
    assert np.array_equal(x[0], f[0:4])
    assert np.array_equal(x[-1], f[6:10])
    assert np.array_equal(y, np.arange(3, 10))  # target at each window's last step


def test_make_windows_padding_keeps_one_window_per_step():
    f = np.arange(6, dtype=float).reshape(3, 2)
    x, y = make_windows(f, window=5, targets=np.array([2, 1, 0]), pad=True)
    assert x.shape == (3, 5, 2)
    assert np.array_equal(x[0][:4], np.repeat(f[:1], 4, axis=0))  # front-padded with first row
    assert np.array_equal(x[-1][-3:], f)
    assert np.array_equal(y, [2, 1, 0])


def test_make_windows_too_short_without_padding_is_empty():
    x, _ = make_windows(np.zeros((3, 2)), window=5)
    assert x.shape == (0, 5, 2)


def test_normalizer_fit_on_train_only_and_handles_constants():
    train = np.column_stack([np.arange(10.0), np.full(10, 7.0)])
    norm = Normalizer.fit(train)
    z = norm.transform(train)
    assert np.allclose(z[:, 0].mean(), 0) and np.allclose(z[:, 0].std(), 1)
    assert np.all(np.isfinite(z)) and np.allclose(z[:, 1], 0)  # constant column: no div by zero
    assert norm.transform(np.array([[100.0, 7.0]]))[0, 0] > 3  # test data does not refit


def test_select_sensor_columns_drops_constant_channels(synth):
    idx = select_sensor_columns(synth.train)
    # 1-based sensors 1,5,10,16,18,19 are constant in the generator
    for s in (1, 5, 10, 16, 18, 19):
        assert s - 1 not in idx
    assert 1 in idx and 6 in idx  # s2 and s7 drift
    assert extract_features(synth.train, idx).shape == (len(synth.train), len(idx))


def test_train_windows_targets_are_capped_and_never_cross_units(synth):
    idx = select_sensor_columns(synth.train)
    norm = Normalizer.fit(extract_features(synth.train, idx))
    x, y, units = build_train_windows(synth.train, idx, norm, window=20)
    assert x.shape[1:] == (20, len(idx))
    assert len(x) == len(y) == len(units)
    assert y.max() <= RUL_CAP and y.min() == 0
    n_units = len(np.unique(synth.train[:, 0]))
    assert len(np.unique(units)) == n_units
    for u in np.unique(units):  # every unit contributes T - W + 1 windows
        t = int((synth.train[:, 0] == u).sum())
        assert (units == u).sum() == t - 19


def test_test_windows_one_per_unit_even_when_short(synth):
    idx = select_sensor_columns(synth.train)
    norm = Normalizer.fit(extract_features(synth.train, idx))
    short = synth.test[synth.test[:, 1] <= 10]  # every unit truncated to 10 cycles
    x = build_test_windows(short, idx, norm, window=30)
    assert x.shape == (len(np.unique(short[:, 0])), 30, len(idx))


def test_summarize_windows_slope_and_shape():
    x = np.zeros((2, 5, 3))
    x[:, :, 0] = np.arange(5)  # slope 1 per step on feature 0
    s = summarize_windows(x)
    assert s.shape == (2, 9)
    assert np.allclose(s[:, 0], 4) and np.allclose(s[:, 3], 2) and np.allclose(s[:, 6], 1)


@pytest.mark.parametrize("bad", [0, -3])
def test_make_windows_rejects_bad_window(bad):
    with pytest.raises(ValueError):
        make_windows(np.zeros((5, 2)), window=bad)
