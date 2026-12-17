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

Trained on GFZ Kp from 1996 to December 2026 (90k windows), with a chronological split: the
test set is the last 15 %, April 2022 to December 2026, which covers solar maximum and the
May 2024 G5 storm. RMSE is in Kp units; storm scores are for Kp ≥ 5 at any horizon.

| Model | RMSE +3h | RMSE +12h | RMSE +24h | Storm POD | Storm FAR | Storm HSS |
|-------|---------:|----------:|----------:|----------:|----------:|----------:|
| Persistence | 0.89 | 1.37 | 1.57 | 0.28 | 0.72 | 0.25 |
| **LSTM** (served) | **0.86** | **1.19** | **1.30** | 0.14 | **0.50** | 0.20 |
| CNN 1D | 0.91 | 1.21 | 1.32 | 0.12 | 0.55 | 0.18 |

POD = share of storms caught, FAR = share of storm alerts that were wrong,
HSS = Heidke skill score (0 = no skill, 1 = perfect).

What this shows:

- The LSTM beats persistence at every horizon, and the gap grows with lead time
  (17 % lower RMSE at +24 h).
- Storms are only 2.7 % of the data, so the loss up-weights storm targets (`--storm-weight 4`).
  Even so, **predicting storm onset from Kp history alone is hard**: storms are driven by solar
  wind structures (CMEs, high-speed streams) that Kp does not see coming. That is why the API
  reports a storm probability per horizon rather than a yes/no, and why solar wind inputs are
  the first item on the roadmap.

Reproduce with `kp-fetch --from-year 1996 && kp-train --epochs 40`; the full report, including
MAE per horizon and loss curves, is written to `models/report.json`.

## Roadmap

- Add solar wind inputs (speed, density, IMF Bz from OMNI / DSCOVR), which drive geomagnetic storms
  and should raise storm detection well above the Kp-only baseline.
- Scheduled retraining and model versioning.
- Deploy the API and connect it to the aurora dashboard.

## Background

This project grew out of [CNN2DvsLSTM](https://github.com/Flagos21/CNN2DvsLSTM), where I compared
CNN and LSTM models to predict solar panel power. Here the same comparison is applied to a real
time-series forecasting problem in space weather, and taken all the way to a served API.

## License

MIT
