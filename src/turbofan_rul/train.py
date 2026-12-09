"""Training pipeline and on-disk run artifacts."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import joblib
import numpy as np
import torch
from torch import nn

from .data import Dataset, load_cmapss
from .metrics import all_metrics
from .models import ALL_MODELS, BASELINES, RulCNN, make_baseline, predict_cnn
from .preprocess import (
    RUL_CAP,
    Normalizer,
    build_test_windows,
    build_train_windows,
    extract_features,
    select_sensor_columns,
    summarize_windows,
)
from .synthetic import generate_synthetic

DEFAULT_RUN_DIR = Path("artifacts") / "run"


@dataclass
class RunConfig:
    """Everything needed to rebuild the data pipeline at evaluation time."""

    subset: str = "FD001"
    data_dir: str = "data/CMAPSS"
    synthetic: bool = False
    synthetic_units: tuple[int, int] = (60, 30)
    window: int = 30
    cap: int = RUL_CAP
    seed: int = 0
    epochs: int = 40
    models: list[str] = field(default_factory=lambda: list(ALL_MODELS))
    sensor_idx: list[int] = field(default_factory=list)
    norm_mean: list[float] = field(default_factory=list)
    norm_std: list[float] = field(default_factory=list)

    @property
    def data_source(self) -> str:
        return "synthetic" if self.synthetic else f"real C-MAPSS {self.subset}"


def load_dataset(cfg: RunConfig) -> Dataset:
    if cfg.synthetic:
        n_train, n_test = cfg.synthetic_units
        return generate_synthetic(n_train, n_test, seed=cfg.seed)
    return load_cmapss(cfg.data_dir, cfg.subset)


def fit_cnn(
    x: np.ndarray, y: np.ndarray, units: np.ndarray, epochs: int = 40, seed: int = 0,
    batch_size: int = 256, lr: float = 1e-3, patience: int = 8,
) -> tuple[RulCNN, list[dict[str, float]]]:  # fmt: skip
    """Train a :class:`RulCNN`, keeping the epoch with the best RMSE on held-out units."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    uniq = np.unique(units)
    val_units = rng.choice(uniq, size=max(1, len(uniq) // 5), replace=False)
    val_mask = np.isin(units, val_units)
    xt = torch.from_numpy(x[~val_mask].astype(np.float32))
    yt = torch.from_numpy(y[~val_mask].astype(np.float32))
    xv = torch.from_numpy(x[val_mask].astype(np.float32))
    yv = y[val_mask]

    model = RulCNN(n_features=x.shape[2], window=x.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    loss_fn = nn.MSELoss()
    best, best_state, stale = float("inf"), None, 0
    history: list[dict[str, float]] = []
    gen = torch.Generator().manual_seed(seed)
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(xt), generator=gen)
        total = 0.0
        for i in range(0, len(perm), batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        val_rmse = float(np.sqrt(np.mean((predict_cnn(model, xv.numpy()) - yv) ** 2)))
        history.append({"epoch": epoch, "train_mse": total / len(xt), "val_rmse": val_rmse})
        if val_rmse < best - 1e-4:
            best, stale = val_rmse, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_run(cfg: RunConfig, out_dir: str | Path = DEFAULT_RUN_DIR) -> dict:
    """Fit the requested models, save artifacts to ``out_dir`` and return a summary."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(cfg)
    cfg.sensor_idx = select_sensor_columns(ds.train)
    feats = extract_features(ds.train, cfg.sensor_idx)
    norm = Normalizer.fit(feats)
    cfg.norm_mean, cfg.norm_std = norm.mean.tolist(), norm.std.tolist()

    x, y, units = build_train_windows(ds.train, cfg.sensor_idx, norm, cfg.window, cfg.cap)
    summary: dict = {"train_windows": int(len(x)), "n_features": int(x.shape[2]), "history": {}}
    for name in cfg.models:
        if name in BASELINES:
            model = make_baseline(name, cfg.seed)
            model.fit(summarize_windows(x), y)
            joblib.dump(model, out / f"{name}.joblib")
        elif name == "cnn":
            cnn, hist = fit_cnn(x, y, units, epochs=cfg.epochs, seed=cfg.seed)
            torch.save(cnn.state_dict(), out / "cnn.pt")
            summary["history"]["cnn"] = hist
        else:
            raise ValueError(f"unknown model {name!r}; choose from {ALL_MODELS}")
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    return summary


def load_config(run_dir: str | Path) -> RunConfig:
    raw = json.loads((Path(run_dir) / "config.json").read_text(encoding="utf-8"))
    raw["synthetic_units"] = tuple(raw["synthetic_units"])
    return RunConfig(**raw)


def evaluate_run(run_dir: str | Path = DEFAULT_RUN_DIR) -> dict:
    """Score every saved model on the test units; writes ``metrics.json``/``predictions.csv``."""
    run = Path(run_dir)
    cfg = load_config(run)
    ds = load_dataset(cfg)
    norm = Normalizer(mean=np.array(cfg.norm_mean), std=np.array(cfg.norm_std))
    xte = build_test_windows(ds.test, cfg.sensor_idx, norm, cfg.window)
    y_true = ds.test_rul
    preds: dict[str, np.ndarray] = {}
    for name in cfg.models:
        if name in BASELINES:
            model = joblib.load(run / f"{name}.joblib")
            preds[name] = np.clip(model.predict(summarize_windows(xte)), 0.0, cfg.cap)
        else:
            cnn = RulCNN(n_features=xte.shape[2], window=xte.shape[1])
            cnn.load_state_dict(torch.load(run / "cnn.pt", map_location="cpu", weights_only=True))
            preds[name] = predict_cnn(cnn, xte)
    metrics = {name: all_metrics(y_true, p) for name, p in preds.items()}
    result = {
        "data_source": cfg.data_source,
        "synthetic": cfg.synthetic,
        "n_test_units": int(len(y_true)),
        "window": cfg.window,
        "rul_cap": cfg.cap,
        "metrics": metrics,
    }
    (run / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    cols = ["true_rul", *preds]
    table = np.column_stack([y_true, *preds.values()])
    np.savetxt(run / "predictions.csv", table, delimiter=",", header=",".join(cols), comments="")
    return result
