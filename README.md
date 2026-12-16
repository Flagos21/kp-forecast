# kp-forecast

Forecasting the planetary **Kp index** up to 24 hours ahead with an LSTM, served through a small
FastAPI service that tells you whether the **aurora australis** might be visible from New Zealand.

It is the prediction backend for an aurora dashboard: the dashboard calls `GET /forecast` and shows
the next 24 hours of Kp, the chance of a geomagnetic storm, and which parts of NZ could see it.

## Why Kp

Kp measures global geomagnetic disturbance on a 0 to 9 scale, every 3 hours. The higher it goes,
the further from the pole an aurora reaches. From New Zealand, roughly:

| Kp | Where an aurora may be visible |
|----|--------------------------------|
| 5  | Southland and Stewart Island, with a clear southern view |
| 6  | Otago and Canterbury |
| 7  | Most of the South Island, possibly the lower North Island |
| 8+ | Much of the country, including the North Island |

These are rules of thumb: you also need dark, clear skies.

## Architecture

```
GFZ Potsdam (Kp since 1932) ──► kp-fetch ──► data/kp_history.csv
                                                   │
                                                   ▼
                                kp-train: LSTM vs CNN1D vs persistence
                                                   │  best model
                                                   ▼
                                     models/kp_forecaster.onnx
                                                   │
NOAA SWPC (live Kp) ──► FastAPI + onnxruntime ◄────┘
                              │
                              ▼
          GET /forecast  ·  GET /kp/recent  ·  GET /health
```

- **Data.** Historical, definitive Kp from [GFZ Potsdam](https://kp.gfz.de/en/data) for training,
  and near-real-time Kp from [NOAA SWPC](https://services.swpc.noaa.gov/products/) for live inference.
- **Features.** A 48-hour window (16 steps of 3 h) of Kp plus day-of-year and UT-hour cycles,
  which capture the equinox effect on geomagnetic activity.
- **Models.** An LSTM and a 1D CNN, each predicting all 8 horizons (+3 h to +24 h) at once,
  compared against persistence ("Kp stays where it is"), which is a strong baseline for Kp.
- **Evaluation.** Chronological train/validation/test split (no future leakage), MAE and RMSE
  per horizon, and storm detection for Kp ≥ 5: hit rate, false alarm ratio and Heidke skill score.
- **Serving.** The best model is exported to ONNX, so the API image runs on onnxruntime without
  PyTorch. Storm probability per horizon comes from the model's validation error.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[train,dev]"

kp-fetch --from-year 1996          # download historical Kp
kp-train                           # train, compare, export models/kp_forecaster.onnx
uvicorn kp_forecast.service.app:app --reload
```

Then open http://localhost:8000/docs.

With Docker (after training):

```bash
docker build -t kp-forecast .
docker run -p 8000:8000 kp-forecast
```

## API

`GET /forecast`

```json
{
  "issued_at": "2024-05-10T22:05:00+00:00",
  "model": "lstm",
  "last_observed": { "time": "2024-05-10T21:00:00+00:00", "kp": 9.0 },
  "forecast": [
    { "time": "2024-05-11T00:00:00+00:00", "kp": 8.4, "p_storm": 0.99 }
  ],
  "summary": {
    "peak_kp": 8.4,
    "peak_time": "2024-05-11T00:00:00+00:00",
    "max_storm_probability": 0.99,
    "aurora_level": "north_island",
    "aurora_message": "Possible across much of the country, including the North Island"
  }
}
```

`GET /kp/recent?hours=72` returns the latest observed Kp values. `GET /health` is for uptime checks.

## Results

_Coming soon: test-set metrics for LSTM, CNN1D and persistence, written by `kp-train` to
`models/report.json`._

## Roadmap

- Add solar wind inputs (speed, density, IMF Bz from OMNI / DSCOVR), which drive geomagnetic storms.
- Scheduled retraining and model versioning.
- Deploy the API and connect it to the aurora dashboard.

## Background

This project grew out of [CNN2DvsLSTM](https://github.com/Flagos21/CNN2DvsLSTM), where I compared
CNN and LSTM models to predict solar panel power. Here the same comparison is applied to a real
time-series forecasting problem in space weather, and taken all the way to a served API.

## License

MIT
