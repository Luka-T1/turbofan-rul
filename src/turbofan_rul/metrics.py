"""Evaluation metrics: RMSE and the asymmetric NASA scoring function."""

from __future__ import annotations

import numpy as np


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared error."""
    d = np.asarray(y_pred, dtype=np.float64) - np.asarray(y_true, dtype=np.float64)
    return float(np.sqrt(np.mean(d**2)))


def nasa_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """The C-MAPSS challenge score (Saxena et al., 2008); lower is better.

    With ``d = y_pred - y_true`` it sums ``exp(-d / 13) - 1`` for early predictions
    (``d < 0``) and ``exp(d / 10) - 1`` for late ones (``d >= 0``). Late predictions are
    punished harder because they mean an engine fails before maintenance is scheduled.
    """
    d = np.asarray(y_pred, dtype=np.float64) - np.asarray(y_true, dtype=np.float64)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)))


def all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {"rmse": rmse(y_true, y_pred), "nasa_score": nasa_score(y_true, y_pred)}
