"""Predicted-vs-true RUL figure."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_LABELS = {"linear": "Linear regression", "gbr": "Gradient boosting", "cnn": "1D-CNN"}
_COLORS = {"linear": "#8b949e", "gbr": "#d29922", "cnn": "#2f81f7"}


def plot_predictions(run_dir: str | Path, out_path: str | Path | None = None) -> Path:
    """Scatter predicted against true RUL for every model in ``run_dir``.

    Needs the ``metrics.json`` and ``predictions.csv`` written by ``evaluate``.
    """
    run = Path(run_dir)
    meta = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    with open(run / "predictions.csv", encoding="utf-8") as fh:
        names = fh.readline().strip().split(",")
    table = np.loadtxt(run / "predictions.csv", delimiter=",", skiprows=1, ndmin=2)
    y_true = table[:, 0]
    models = names[1:]

    fig, axes = plt.subplots(1, len(models), figsize=(4.4 * len(models), 4.4), squeeze=False)
    lim = float(max(y_true.max(), table[:, 1:].max())) * 1.05
    for ax, (j, name) in zip(axes[0], enumerate(models, start=1), strict=True):
        ax.plot([0, lim], [0, lim], color="#484f58", lw=1, ls="--", label="ideal")
        ax.scatter(y_true, table[:, j], s=22, alpha=0.8, color=_COLORS.get(name, "#2f81f7"))
        m = meta["metrics"][name]
        ax.set_title(
            f"{_LABELS.get(name, name)}\nRMSE {m['rmse']:.1f}  score {m['nasa_score']:.0f}"
        )
        ax.set_xlabel("true RUL (cycles)")
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_aspect("equal")
        ax.grid(alpha=0.25)
    axes[0][0].set_ylabel("predicted RUL (cycles)")
    fig.suptitle(f"Predicted vs true RUL ({meta['data_source']}, test units)", y=1.02)
    fig.tight_layout()
    out = Path(out_path) if out_path else run / "predicted_vs_true.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out
