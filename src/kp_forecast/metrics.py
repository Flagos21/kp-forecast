"""Forecast metrics, including storm detection which is what matters for aurora alerts."""

from __future__ import annotations

import math

import numpy as np

from kp_forecast.config import STORM_THRESHOLD


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, list[float]]:
    """MAE and RMSE per forecast horizon."""
    err = y_pred - y_true
    return {
        "mae": np.abs(err).mean(axis=0).round(4).tolist(),
        "rmse": np.sqrt((err**2).mean(axis=0)).round(4).tolist(),
    }


def storm_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, threshold: float = STORM_THRESHOLD
) -> dict[str, float]:
    """Hit rate (POD), false alarm ratio and Heidke skill score for Kp >= threshold."""
    obs, fc = y_true >= threshold, y_pred >= threshold
    hits = float((obs & fc).sum())
    misses = float((obs & ~fc).sum())
    false_alarms = float((~obs & fc).sum())
    negatives = float((~obs & ~fc).sum())
    n = hits + misses + false_alarms + negatives
    pod = hits / (hits + misses) if hits + misses else math.nan
    far = false_alarms / (hits + false_alarms) if hits + false_alarms else math.nan
    expected = (
        (hits + misses) * (hits + false_alarms) + (negatives + misses) * (negatives + false_alarms)
    ) / n
    hss = (hits + negatives - expected) / (n - expected) if n != expected else math.nan
    return {"pod": round(pod, 4), "far": round(far, 4), "hss": round(hss, 4)}


def exceedance_probability(
    pred: np.ndarray, rmse: np.ndarray, threshold: float = STORM_THRESHOLD
) -> np.ndarray:
    """P(Kp >= threshold), assuming Gaussian errors with the validation RMSE of each horizon."""
    z = (threshold - pred) / np.maximum(rmse, 1e-6)
    return 0.5 * np.array([math.erfc(v / math.sqrt(2)) for v in np.ravel(z)]).reshape(np.shape(z))
