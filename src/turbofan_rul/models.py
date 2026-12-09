"""Models: scikit-learn baselines and a small PyTorch 1D-CNN."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from .preprocess import RUL_CAP

BASELINES = ("linear", "gbr")
ALL_MODELS = (*BASELINES, "cnn")


def make_baseline(name: str, seed: int = 0):
    """Return an unfitted scikit-learn regressor operating on summarised windows."""
    if name == "linear":
        return make_pipeline(StandardScaler(), LinearRegression())
    if name == "gbr":
        return HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31, random_state=seed
        )
    raise ValueError(f"unknown baseline {name!r}; choose from {BASELINES}")


class RulCNN(nn.Module):
    """Three 1D convolutions over the time axis followed by a small MLP head.

    Input ``[batch, window, n_features]``; output ``[batch]`` in units of cycles. The
    network predicts RUL / ``scale`` internally so the output layer works on an O(1) range.
    """

    def __init__(
        self, n_features: int, window: int, channels: int = 32, hidden: int = 64,
        dropout: float = 0.2, scale: float = float(RUL_CAP),
    ) -> None:  # fmt: skip
        super().__init__()
        self.scale = scale
        self.conv = nn.Sequential(
            nn.Conv1d(n_features, channels, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(channels * window, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.conv(x.transpose(1, 2))  # [B, C, W]
        return self.head(z).squeeze(-1) * self.scale


@torch.no_grad()
def predict_cnn(model: RulCNN, x: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    """Batched CPU inference; predictions are clipped to ``[0, scale]``."""
    model.eval()
    out = []
    for i in range(0, len(x), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(x[i : i + batch_size], dtype=np.float32))
        out.append(model(xb).numpy())
    return np.clip(np.concatenate(out), 0.0, model.scale)
