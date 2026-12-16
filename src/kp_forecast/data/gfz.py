"""Historical Kp from GFZ Potsdam (definitive since 1932).

API docs: https://kp.gfz.de/en/data
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pandas as pd

GFZ_URL = "https://kp.gfz.de/app/json/"


def parse_gfz(payload: dict) -> pd.Series:
    """Turn the GFZ JSON payload ({"datetime": [...], "Kp": [...]}) into a UTC Series."""
    index = pd.to_datetime(payload["datetime"], utc=True)
    series = pd.Series(payload["Kp"], index=index, name="kp", dtype="float64")
    return series[series >= 0].sort_index()  # GFZ uses -1 for missing values


def fetch_kp(start: datetime, end: datetime, client: httpx.Client | None = None) -> pd.Series:
    params = {
        "start": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "end": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "index": "Kp",
    }
    own = client is None
    client = client or httpx.Client(timeout=60)
    try:
        response = client.get(GFZ_URL, params=params)
        response.raise_for_status()
        return parse_gfz(response.json())
    finally:
        if own:
            client.close()


def fetch_years(first_year: int, last_year: int) -> pd.Series:
    """Fetch year by year to keep each request small."""
    parts = []
    with httpx.Client(timeout=60) as client:
        for year in range(first_year, last_year + 1):
            start = datetime(year, 1, 1, tzinfo=timezone.utc)
            end = datetime(year, 12, 31, 21, tzinfo=timezone.utc)
            parts.append(fetch_kp(start, end, client))
    return pd.concat(parts).loc[lambda s: ~s.index.duplicated()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Download historical Kp from GFZ Potsdam")
    parser.add_argument("--from-year", type=int, default=1996)
    parser.add_argument("--to-year", type=int, default=datetime.now(timezone.utc).year)
    parser.add_argument("--out", type=Path, default=Path("data/kp_history.csv"))
    args = parser.parse_args()

    series = fetch_years(args.from_year, args.to_year)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    series.to_csv(args.out, index_label="time")
    print(f"Saved {len(series):,} Kp values to {args.out}")


if __name__ == "__main__":
    main()
