"""Near-real-time Kp from NOAA SWPC, used as live input for the API.

NOAA has announced format changes for its products in 2026, so the parser
accepts both the legacy "list of rows with a header row" layout and a
"list of objects" layout.
"""

from __future__ import annotations

import httpx
import pandas as pd

SWPC_KP_URL = "https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json"

_TIME_KEYS = ("time_tag", "time", "datetime")
_KP_KEYS = ("Kp", "kp", "kp_index", "estimated_kp")


def _pick(record: dict, keys: tuple[str, ...]):
    for key in keys:
        if key in record:
            return record[key]
    raise KeyError(f"none of {keys} in SWPC record: {sorted(record)}")


def parse_swpc(payload: list) -> pd.Series:
    if not payload:
        return pd.Series(dtype="float64", name="kp")
    if isinstance(payload[0], list):  # legacy: first row is the header
        header, *rows = payload
        records = [dict(zip(header, row, strict=False)) for row in rows]
    else:
        records = payload
    times = pd.to_datetime([_pick(r, _TIME_KEYS) for r in records], utc=True)
    values = pd.to_numeric([_pick(r, _KP_KEYS) for r in records], errors="coerce")
    series = pd.Series(values, index=times, name="kp", dtype="float64").dropna()
    return series[~series.index.duplicated(keep="last")].sort_index()


def fetch_recent_kp(client: httpx.Client | None = None) -> pd.Series:
    own = client is None
    client = client or httpx.Client(timeout=30)
    try:
        response = client.get(SWPC_KP_URL)
        response.raise_for_status()
        return parse_swpc(response.json())
    finally:
        if own:
            client.close()
