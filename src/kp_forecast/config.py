"""Shared settings. Kp is published every 3 hours, so one step = 3 h."""

from dataclasses import dataclass
from pathlib import Path

STEP_HOURS = 3
STORM_THRESHOLD = 5.0  # Kp >= 5 is a G1 geomagnetic storm


@dataclass(frozen=True)
class WindowConfig:
    lookback: int = 16  # 16 steps = 48 h of history
    horizon: int = 8  # 8 steps = forecast up to +24 h


DEFAULT_WINDOW = WindowConfig()


DATA_DIR = Path("data")
MODEL_DIR = Path("models")
