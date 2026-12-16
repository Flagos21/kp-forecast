import numpy as np

from kp_forecast.aurora import aurora_level
from kp_forecast.metrics import exceedance_probability, regression_metrics, storm_metrics


def test_regression_metrics_per_horizon():
    y = np.array([[1.0, 2.0], [3.0, 4.0]])
    m = regression_metrics(y, y + np.array([1.0, 0.0]))
    assert m["mae"] == [1.0, 0.0]


def test_storm_metrics_perfect_forecast():
    y = np.array([[1.0], [6.0], [2.0], [7.0]])
    m = storm_metrics(y, y)
    assert m["pod"] == 1.0 and m["far"] == 0.0 and m["hss"] == 1.0


def test_exceedance_probability_is_half_at_threshold():
    p = exceedance_probability(np.array([5.0, 9.0, 0.0]), np.array([1.0, 1.0, 1.0]))
    assert abs(p[0] - 0.5) < 1e-6 and p[1] > 0.99 and p[2] < 0.01


def test_aurora_levels():
    assert aurora_level(2).code == "unlikely"
    assert aurora_level(5.33).code == "deep_south"
    assert aurora_level(9).code == "north_island"
