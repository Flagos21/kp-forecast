from kp_forecast.data.gfz import parse_gfz
from kp_forecast.data.swpc import parse_swpc


def test_parse_gfz_drops_missing():
    payload = {"datetime": ["2024-05-10T00:00:00Z", "2024-05-10T03:00:00Z"], "Kp": [8.667, -1]}
    s = parse_gfz(payload)
    assert len(s) == 1 and s.iloc[0] == 8.667


def test_parse_swpc_legacy_rows():
    payload = [
        ["time_tag", "Kp", "a_running", "station_count"],
        ["2024-05-10 21:00:00.000", "9.00", "400", "8"],
        ["2024-05-10 18:00:00.000", "8.67", "300", "8"],
    ]
    s = parse_swpc(payload)
    assert list(s.values) == [8.67, 9.0]
    assert str(s.index.tz) == "UTC"


def test_parse_swpc_object_records():
    payload = [
        {"time_tag": "2024-05-10T18:00:00", "kp_index": 8.67},
        {"time_tag": "2024-05-10T21:00:00", "kp_index": 9},
    ]
    assert parse_swpc(payload).iloc[-1] == 9.0
