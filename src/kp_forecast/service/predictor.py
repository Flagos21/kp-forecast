"""Lightweight inference with onnxruntime, so the API image does not need PyTorch."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd

from kp_forecast.aurora import aurora_level
from kp_forecast.config import STEP_HOURS, WindowConfig
from kp_forecast.features import KP_MAX, latest_window
from kp_forecast.metrics import exceedance_probability


@dataclass
class ForecastPoint:
    time: pd.Timestamp
    kp: float
    p_storm: float


class Predictor:
    def __init__(self, model_dir: Path):
        meta = json.loads((model_dir / "model_meta.json").read_text())
        self.cfg = WindowConfig(lookback=meta["lookback"], horizon=meta["horizon"])
        self.rmse = np.asarray(meta["val_rmse"], dtype="float32")
        self.model_name = meta["model"]
        self.session = ort.InferenceSession(
            str(model_dir / "kp_forecaster.onnx"), providers=["CPUExecutionProvider"]
        )

    def forecast(self, kp: pd.Series) -> list[ForecastPoint]:
        window = latest_window(kp, self.cfg)
        raw = self.session.run(None, {"window": window})[0][0]
        pred = np.clip(raw, 0.0, KP_MAX)
        prob = exceedance_probability(pred, self.rmse)
        start = kp.index.max()
        return [
            ForecastPoint(
                start + pd.Timedelta(hours=STEP_HOURS * (i + 1)),
                round(float(k), 2),
                round(float(p), 3),
            )
            for i, (k, p) in enumerate(zip(pred, prob, strict=True))
        ]

    @staticmethod
    def summary(points: list[ForecastPoint]) -> dict:
        peak = max(points, key=lambda p: p.kp)
        level = aurora_level(peak.kp)
        return {
            "peak_kp": peak.kp,
            "peak_time": peak.time.isoformat(),
            "max_storm_probability": max(p.p_storm for p in points),
            "aurora_level": level.code,
            "aurora_message": level.region,
        }
