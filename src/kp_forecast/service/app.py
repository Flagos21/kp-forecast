"""FastAPI service: Kp forecast for the next 24 h and NZ aurora visibility."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from kp_forecast import __version__
from kp_forecast.data.swpc import fetch_recent_kp
from kp_forecast.service.predictor import Predictor

CACHE_SECONDS = int(os.getenv("KP_CACHE_SECONDS", "900"))


class KpPoint(BaseModel):
    time: str
    kp: float


class ForecastPointOut(KpPoint):
    p_storm: float


class ForecastOut(BaseModel):
    issued_at: str
    model: str
    last_observed: KpPoint
    forecast: list[ForecastPointOut]
    summary: dict


def create_app(
    predictor: Predictor | None = None, source: Callable[[], pd.Series] = fetch_recent_kp
) -> FastAPI:
    app = FastAPI(
        title="Kp Forecast API",
        version=__version__,
        description="Kp index forecast for aurora alerts in New Zealand",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
        allow_methods=["GET"],
        allow_headers=["*"],
    )
    state: dict = {"predictor": predictor, "kp": None, "fetched_at": 0.0}

    def get_predictor() -> Predictor:
        if state["predictor"] is None:
            state["predictor"] = Predictor(Path(os.getenv("KP_MODEL_DIR", "models")))
        return state["predictor"]

    def recent_kp() -> pd.Series:
        if state["kp"] is None or time.monotonic() - state["fetched_at"] > CACHE_SECONDS:
            try:
                state["kp"] = source()
                state["fetched_at"] = time.monotonic()
            except Exception as exc:  # upstream outage: serve stale data if we have it
                if state["kp"] is None:
                    raise HTTPException(503, f"Kp source unavailable: {exc}") from exc
        return state["kp"]

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__}

    @app.get("/kp/recent", response_model=list[KpPoint])
    def kp_recent(hours: int = 72) -> list[KpPoint]:
        kp = recent_kp()
        kp = kp[kp.index >= kp.index.max() - pd.Timedelta(hours=hours)]
        return [KpPoint(time=t.isoformat(), kp=float(v)) for t, v in kp.items()]

    @app.get("/forecast", response_model=ForecastOut)
    def forecast() -> ForecastOut:
        kp = recent_kp()
        predictor = get_predictor()
        try:
            points = predictor.forecast(kp)
        except ValueError as exc:
            raise HTTPException(503, str(exc)) from exc
        return ForecastOut(
            issued_at=pd.Timestamp.now(tz="UTC").isoformat(),
            model=predictor.model_name,
            last_observed=KpPoint(time=kp.index.max().isoformat(), kp=float(kp.iloc[-1])),
            forecast=[
                ForecastPointOut(time=p.time.isoformat(), kp=p.kp, p_storm=p.p_storm)
                for p in points
            ],
            summary=predictor.summary(points),
        )

    return app


app = create_app()
