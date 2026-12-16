"""Sequence models compared in this project: LSTM and a 1D CNN, plus a persistence baseline."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from kp_forecast.features import KP_MAX


class LSTMForecaster(nn.Module):
    def __init__(
        self, n_features: int, horizon: int, hidden: int = 64, layers: int = 2, dropout: float = 0.2
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            n_features, hidden, num_layers=layers, batch_first=True, dropout=dropout
        )
        self.head = nn.Sequential(nn.Linear(hidden, 64), nn.ReLU(), nn.Linear(64, horizon))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1]) * KP_MAX  # predict in Kp units


class CNN1DForecaster(nn.Module):
    """Temporal convolutions over the lookback window."""

    def __init__(self, n_features: int, horizon: int, lookback: int, channels: int = 32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_features, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(channels * lookback, 64), nn.ReLU(), nn.Linear(64, horizon)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.conv(x.transpose(1, 2))) * KP_MAX


def persistence(X: np.ndarray, horizon: int) -> np.ndarray:
    """Baseline: the last observed Kp repeats for every horizon."""
    last = X[:, -1, 0] * KP_MAX
    return np.repeat(last[:, None], horizon, axis=1)


def build(name: str, n_features: int, horizon: int, lookback: int) -> nn.Module:
    if name == "lstm":
        return LSTMForecaster(n_features, horizon)
    if name == "cnn1d":
        return CNN1DForecaster(n_features, horizon, lookback)
    raise ValueError(f"unknown model {name!r}")
