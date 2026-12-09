"""RUL labelling, feature selection, normalization and sliding-window construction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import N_SENSORS, N_SETTINGS, split_units

RUL_CAP = 125
_SENSOR_START = 2 + N_SETTINGS  # first sensor column in a raw C-MAPSS array


def cap_rul(rul: np.ndarray, cap: float = RUL_CAP) -> np.ndarray:
    """Piecewise-linear RUL target: ``min(rul, cap)``.

    Early in life engines show no measurable wear, so the "true" RUL there is
    unobservable. Capping it (125 cycles is the common choice) gives a flat plateau
    followed by a linear decrease to zero.
    """
    return np.minimum(np.asarray(rul, dtype=np.float64), cap)


def compute_rul(cycles: np.ndarray) -> np.ndarray:
    """Uncapped RUL for one run-to-failure unit: ``max_cycle - cycle``."""
    cycles = np.asarray(cycles, dtype=np.float64)
    return cycles.max() - cycles


def select_sensor_columns(train: np.ndarray, rel_std_threshold: float = 1e-3) -> list[int]:
    """Indices (into the 21 sensors) of channels that actually vary in the training data.

    A sensor is dropped when its standard deviation relative to its mean magnitude is
    below ``rel_std_threshold`` (constant or quantisation-only channels).
    """
    sensors = train[:, _SENSOR_START : _SENSOR_START + N_SENSORS]
    std = sensors.std(axis=0)
    scale = np.abs(sensors.mean(axis=0)) + 1e-12
    keep = np.flatnonzero(std / scale > rel_std_threshold)
    return [int(i) for i in keep]


@dataclass(frozen=True)
class Normalizer:
    """Per-feature standardisation fitted on training data only."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> Normalizer:
        std = x.std(axis=0)
        return cls(mean=x.mean(axis=0), std=np.where(std < 1e-12, 1.0, std))

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std


def extract_features(arr: np.ndarray, sensor_idx: list[int]) -> np.ndarray:
    """Pull the chosen sensor columns out of a raw C-MAPSS array -> ``[n_rows, n_features]``."""
    cols = [_SENSOR_START + i for i in sensor_idx]
    return arr[:, cols]


def make_windows(
    features: np.ndarray, window: int, targets: np.ndarray | None = None, pad: bool = False
) -> tuple[np.ndarray, np.ndarray | None]:
    """Sliding windows (stride 1) over one unit's ``[T, F]`` feature matrix.

    Returns ``X`` of shape ``[n_windows, window, F]`` and, if ``targets`` (``[T]``) is
    given, ``y`` with the target at each window's last step. With ``pad=False`` only
    full windows are produced (``T - window + 1`` of them, none if ``T < window``). With
    ``pad=True`` the first row is repeated at the front so every time step gets a window
    (``T`` windows).
    """
    if window < 1:
        raise ValueError("window must be >= 1")
    if pad:
        features = np.concatenate([np.repeat(features[:1], window - 1, axis=0), features], axis=0)
    n = features.shape[0] - window + 1
    if n <= 0:
        shape = (0, window, features.shape[1])
        return np.empty(shape, dtype=features.dtype), (None if targets is None else np.empty(0))
    idx = np.arange(window)[None, :] + np.arange(n)[:, None]
    x = features[idx]
    if targets is None:
        return x, None
    y = np.asarray(targets)[window - 1 :] if not pad else np.asarray(targets)
    return x, y


def build_train_windows(
    train: np.ndarray,
    sensor_idx: list[int],
    norm: Normalizer,
    window: int,
    cap: float = RUL_CAP,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Windows, capped RUL targets and unit ids for every training unit."""
    xs, ys, us = [], [], []
    for unit in split_units(train):
        feats = norm.transform(extract_features(unit, sensor_idx))
        rul = cap_rul(compute_rul(unit[:, 1]), cap)
        x, y = make_windows(feats, window, rul, pad=False)
        if len(x):
            xs.append(x)
            ys.append(y)
            us.append(np.full(len(x), unit[0, 0]))
    if not xs:
        raise ValueError(f"no training unit is at least {window} cycles long")
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(us)


def build_test_windows(
    test: np.ndarray, sensor_idx: list[int], norm: Normalizer, window: int
) -> np.ndarray:
    """One window per test unit, ending at the unit's last observed cycle.

    Units shorter than ``window`` are front-padded with their first row.
    """
    xs = []
    for unit in split_units(test):
        feats = norm.transform(extract_features(unit, sensor_idx))
        x, _ = make_windows(feats, window, pad=True)
        xs.append(x[-1])
    return np.stack(xs)


def summarize_windows(x: np.ndarray) -> np.ndarray:
    """Flat features for the scikit-learn baselines: last step, window mean, window slope.

    ``[n, window, F] -> [n, 3 * F]``. The slope is ``(last - first) / (window - 1)``.
    """
    window = x.shape[1]
    last = x[:, -1, :]
    mean = x.mean(axis=1)
    slope = (x[:, -1, :] - x[:, 0, :]) / max(window - 1, 1)
    return np.concatenate([last, mean, slope], axis=1)
