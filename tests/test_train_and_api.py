import json

import pytest
from fastapi.testclient import TestClient

from kp_forecast.service.app import create_app
from kp_forecast.service.predictor import Predictor
from kp_forecast.train import run


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    from tests.conftest import synthetic_kp

    out = tmp_path_factory.mktemp("models")
    run(synthetic_kp(days=200), out, epochs=2, patience=2)
    return out


def test_training_writes_artifacts(model_dir):
    report = json.loads((model_dir / "report.json").read_text())
    assert {"persistence", "lstm", "cnn1d"} <= report.keys()
    assert (model_dir / "kp_forecaster.onnx").exists()


def test_api_forecast(model_dir, kp_series):
    client = TestClient(create_app(Predictor(model_dir), source=lambda: kp_series))
    assert client.get("/health").json()["status"] == "ok"

    body = client.get("/forecast").json()
    assert len(body["forecast"]) == 8
    assert all(0 <= p["kp"] <= 9 and 0 <= p["p_storm"] <= 1 for p in body["forecast"])
    assert body["summary"]["aurora_level"]

    recent = client.get("/kp/recent", params={"hours": 24}).json()
    assert len(recent) == 9


def test_api_returns_503_when_source_down(model_dir):
    def broken():
        raise ConnectionError("SWPC down")

    client = TestClient(create_app(Predictor(model_dir), source=broken))
    assert client.get("/forecast").status_code == 503
