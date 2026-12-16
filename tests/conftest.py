import numpy as np
import pandas as pd
import pytest


def synthetic_kp(days: int = 120, seed: int = 0) -> pd.Series:
    """Kp-like series: 27-day solar rotation cycle plus noise and a few storms."""
    rng = np.random.default_rng(seed)
    index = pd.date_range("2024-01-01", periods=days * 8, freq="3h", tz="UTC")
    t = np.arange(len(index))
    base = 2.0 + 1.2 * np.sin(2 * np.pi * t / (27 * 8)) + rng.normal(0, 0.6, len(t))
    for start in rng.choice(len(t) - 10, size=4, replace=False):
        base[start : start + 6] += rng.uniform(3, 5)
    return pd.Series(np.clip(np.round(base * 3) / 3, 0, 9), index=index, name="kp")


@pytest.fixture
def kp_series() -> pd.Series:
    return synthetic_kp()
