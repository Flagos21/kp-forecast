import numpy as np

from kp_forecast.config import WindowConfig
from kp_forecast.features import N_FEATURES, chronological_split, latest_window, make_windows


def test_window_shapes_and_alignment(kp_series):
    cfg = WindowConfig(lookback=4, horizon=2)
    X, y = make_windows(kp_series, cfg)
    assert X.shape == (len(kp_series) - 5, 4, N_FEATURES)
    assert y.shape == (len(kp_series) - 5, 2)
    # target of the first window is the value right after its lookback
    np.testing.assert_allclose(y[0, 0], kp_series.iloc[4])
    np.testing.assert_allclose(X[1, -1, 0] * 9, kp_series.iloc[4], rtol=1e-6)


def test_windows_with_long_gaps_are_dropped(kp_series):
    cfg = WindowConfig(lookback=4, horizon=2)
    gappy = kp_series.drop(kp_series.index[100:110])
    X_full, _ = make_windows(kp_series, cfg)
    X_gap, _ = make_windows(gappy, cfg)
    assert len(X_gap) < len(X_full)
    assert not np.isnan(X_gap).any()


def test_split_is_chronological(kp_series):
    X, y = make_windows(kp_series)
    splits = chronological_split(X, y)
    assert sum(len(v[0]) for v in splits.values()) == len(X)
    np.testing.assert_array_equal(splits["test"][1][-1], y[-1])


def test_latest_window(kp_series):
    w = latest_window(kp_series)
    assert w.shape == (1, WindowConfig().lookback, N_FEATURES)
