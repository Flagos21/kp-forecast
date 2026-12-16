"""Turn a Kp time series into supervised (X, y) windows for sequence models."""

from __future__ import annotations

import numpy as np
import pandas as pd

from kp_forecast.config import DEFAULT_WINDOW, STEP_HOURS, WindowConfig

KP_MAX = 9.0
N_FEATURES = 5  # kp, sin/cos day of year, sin/cos UT hour


def regularize(kp: pd.Series, max_gap_steps: int = 2) -> pd.Series:
    """Put the series on a strict 3-hour grid and fill only short gaps."""
    kp = kp.sort_index()
    grid = pd.date_range(kp.index[0], kp.index[-1], freq=f"{STEP_HOURS}h")
    return kp.reindex(grid).ffill(limit=max_gap_steps)


def feature_matrix(kp: pd.Series) -> np.ndarray:
    """Per-step features. Seasonal terms capture the equinox effect on geomagnetic activity."""
    index = pd.DatetimeIndex(kp.index)
    doy = 2 * np.pi * index.dayofyear.to_numpy() / 365.25
    hour = 2 * np.pi * index.hour.to_numpy() / 24
    return np.column_stack(
        [
            kp.to_numpy() / KP_MAX,
            np.sin(doy),
            np.cos(doy),
            np.sin(hour),
            np.cos(hour),
        ]
    ).astype("float32")


def make_windows(
    kp: pd.Series, cfg: WindowConfig = DEFAULT_WINDOW
) -> tuple[np.ndarray, np.ndarray]:
    """Return X with shape (n, lookback, features) and y with shape (n, horizon), in Kp units.

    Windows touching a missing value are dropped, never imputed.
    """
    kp = regularize(kp)
    feats = feature_matrix(kp)
    target = kp.to_numpy(dtype="float32")
    total = cfg.lookback + cfg.horizon
    n = len(kp) - total + 1
    if n <= 0:
        return np.empty((0, cfg.lookback, N_FEATURES), "float32"), np.empty(
            (0, cfg.horizon), "float32"
        )

    idx = np.arange(n)[:, None]
    X = feats[idx + np.arange(cfg.lookback)]
    y = target[idx + cfg.lookback + np.arange(cfg.horizon)]
    ok = ~np.isnan(X).any(axis=(1, 2)) & ~np.isnan(y).any(axis=1)
    return X[ok], y[ok]


def latest_window(kp: pd.Series, cfg: WindowConfig = DEFAULT_WINDOW) -> np.ndarray:
    """The most recent lookback window, shape (1, lookback, features), for live inference."""
    kp = regularize(kp).iloc[-cfg.lookback :]
    if len(kp) < cfg.lookback or kp.isna().any():
        raise ValueError(f"need {cfg.lookback} consecutive Kp values, got {kp.notna().sum()}")
    return feature_matrix(kp)[None, ...]


def chronological_split(
    X: np.ndarray, y: np.ndarray, val_frac: float = 0.15, test_frac: float = 0.15
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Split in time order. A random split would leak the future into training."""
    n = len(X)
    n_test, n_val = int(n * test_frac), int(n * val_frac)
    a, b = n - n_test - n_val, n - n_test
    return {"train": (X[:a], y[:a]), "val": (X[a:b], y[a:b]), "test": (X[b:], y[b:])}
