"""Train LSTM and CNN1D forecasters, compare them with persistence, export the best to ONNX."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from kp_forecast.config import DEFAULT_WINDOW, MODEL_DIR, STORM_THRESHOLD, WindowConfig
from kp_forecast.features import N_FEATURES, chronological_split, make_windows
from kp_forecast.metrics import regression_metrics, storm_metrics
from kp_forecast.models import build, persistence


def load_history(path: Path) -> pd.Series:
    df = pd.read_csv(path, parse_dates=["time"], index_col="time")
    return df["kp"]


def predict(model: nn.Module, X: np.ndarray, batch: int = 2048) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return np.concatenate(
            [model(torch.from_numpy(X[i : i + batch])).numpy() for i in range(0, len(X), batch)]
        )


def weighted_mse(pred: torch.Tensor, target: torch.Tensor, storm_weight: float) -> torch.Tensor:
    """MSE that up-weights storm targets, which are rare but are what aurora alerts care about."""
    weights = 1.0 + storm_weight * (target >= STORM_THRESHOLD).float()
    return (weights * (pred - target) ** 2).mean()


def fit(
    model: nn.Module,
    train,
    val,
    epochs: int,
    lr: float,
    patience: int,
    seed: int,
    storm_weight: float = 0.0,
) -> dict:
    torch.manual_seed(seed)
    loader = DataLoader(TensorDataset(*map(torch.from_numpy, train)), batch_size=256, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state, wait, history = float("inf"), None, 0, {"loss": [], "val_loss": []}
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            loss = weighted_mse(model(xb), yb, storm_weight)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        val_loss = float(((predict(model, val[0]) - val[1]) ** 2).mean())
        history["loss"].append(total / len(train[0]))
        history["val_loss"].append(val_loss)
        print(f"  epoch {epoch + 1:3d}  loss {history['loss'][-1]:.4f}  val {val_loss:.4f}")
        if val_loss < best:
            best, best_state, wait = (
                val_loss,
                {k: v.clone() for k, v in model.state_dict().items()},
                0,
            )
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return history


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {**regression_metrics(y_true, y_pred), "storm": storm_metrics(y_true, y_pred)}


def export_onnx(model: nn.Module, cfg: WindowConfig, path: Path) -> None:
    model.eval()
    dummy = torch.zeros(1, cfg.lookback, N_FEATURES)
    torch.onnx.export(
        model,
        dummy,
        path,
        input_names=["window"],
        output_names=["kp"],
        dynamic_axes={"window": {0: "batch"}, "kp": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )


def run(
    kp: pd.Series,
    out_dir: Path,
    epochs: int = 50,
    lr: float = 1e-3,
    patience: int = 5,
    seed: int = 42,
    cfg: WindowConfig = DEFAULT_WINDOW,
    storm_weight: float = 4.0,
) -> dict:
    X, y = make_windows(kp, cfg)
    splits = chronological_split(X, y)
    print(f"windows: {len(X):,}  " + "  ".join(f"{k}={len(v[0]):,}" for k, v in splits.items()))
    X_test, y_test = splits["test"]

    report = {"persistence": evaluate(y_test, persistence(X_test, cfg.horizon))}
    trained = {}
    for name in ("lstm", "cnn1d"):
        print(f"training {name}")
        model = build(name, N_FEATURES, cfg.horizon, cfg.lookback)
        history = fit(
            model, splits["train"], splits["val"], epochs, lr, patience, seed, storm_weight
        )
        report[name] = evaluate(y_test, predict(model, X_test))
        val_pred = predict(model, splits["val"][0])
        report[name]["val_rmse"] = regression_metrics(splits["val"][1], val_pred)["rmse"]
        report[name]["history"] = history
        trained[name] = model

    best = min(trained, key=lambda n: float(np.mean(report[n]["rmse"])))
    out_dir.mkdir(parents=True, exist_ok=True)
    export_onnx(trained[best], cfg, out_dir / "kp_forecaster.onnx")
    meta = {
        "model": best,
        "lookback": cfg.lookback,
        "horizon": cfg.horizon,
        "val_rmse": report[best]["val_rmse"],
        "trained_until": str(kp.index[-1]),
    }
    (out_dir / "model_meta.json").write_text(json.dumps(meta, indent=2))
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    print(f"best model: {best}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Kp forecasters")
    parser.add_argument("--data", type=Path, default=Path("data/kp_history.csv"))
    parser.add_argument("--out", type=Path, default=MODEL_DIR)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--storm-weight", type=float, default=4.0)
    args = parser.parse_args()
    run(load_history(args.data), args.out, epochs=args.epochs, storm_weight=args.storm_weight)


if __name__ == "__main__":
    main()
