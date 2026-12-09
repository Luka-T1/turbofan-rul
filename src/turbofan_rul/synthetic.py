"""SYNTHETIC turbofan-like degradation data. Not NASA data.

This generator exists so tests and CI can exercise the full pipeline offline. It mimics
the *shape* of C-MAPSS (same 26-column layout, run-to-failure train units, truncated test
units with a known RUL) but the signals are made up: each sensor follows a noisy monotone
drift whose speed depends on a per-unit health trajectory. Metrics measured on it say
nothing about real engines.
"""

from __future__ import annotations

import numpy as np

from .data import N_SENSORS, N_SETTINGS, Dataset

# Sensors that carry degradation signal (sign gives the drift direction); the rest are
# either constant or pure noise, like the uninformative channels in real C-MAPSS.
_DRIFT = {2: 1.0, 3: 1.0, 4: 1.0, 7: -1.0, 8: 1.0, 9: 0.6, 11: 1.0, 12: -1.0, 13: 1.0,
          14: 0.6, 15: 1.0, 17: 1.0, 20: -1.0, 21: -1.0}  # fmt: skip
_CONSTANT = (1, 5, 10, 16, 18, 19)


def _make_unit(unit: int, life: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(1, life + 1, dtype=np.float64)
    # Health index decays slowly then accelerates, like a damage-propagation curve.
    progress = t / life
    wear = progress**2.2
    rows = np.zeros((life, 2 + N_SETTINGS + N_SENSORS))
    rows[:, 0] = unit
    rows[:, 1] = t
    rows[:, 2:5] = rng.normal(0.0, [0.002, 0.0003, 1e-9], size=(life, 3))
    rows[:, 4] = 100.0
    unit_offset = rng.normal(0.0, 1.0, size=N_SENSORS)
    for s in range(1, N_SENSORS + 1):
        base = 50.0 * s * (1.0 + 0.01 * unit_offset[s - 1])
        col = 5 + s - 1
        if s in _CONSTANT:
            rows[:, col] = 100.0 + s
        elif s in _DRIFT:
            scale = 0.03 * base
            rows[:, col] = base + _DRIFT[s] * scale * wear * 4.0 + rng.normal(0, 0.1 * scale, life)
        else:
            rows[:, col] = base + rng.normal(0, 0.1 * 0.03 * base, life)
    return rows


def generate_synthetic(
    n_train_units: int = 60, n_test_units: int = 30, seed: int = 0, name: str = "SYNTHETIC"
) -> Dataset:
    """Build a synthetic :class:`~turbofan_rul.data.Dataset` (clearly not real data)."""
    rng = np.random.default_rng(seed)
    train = []
    for u in range(1, n_train_units + 1):
        life = int(np.clip(rng.normal(210, 40), 130, 340))
        train.append(_make_unit(u, life, rng))
    test, test_rul = [], []
    for u in range(1, n_test_units + 1):
        life = int(np.clip(rng.normal(210, 40), 130, 340))
        unit = _make_unit(u, life, rng)
        cut = int(rng.integers(35, life - 1))  # leave at least 35 cycles and 1 cycle of RUL
        test.append(unit[:cut])
        test_rul.append(life - cut)
    return Dataset(
        train=np.vstack(train),
        test=np.vstack(test),
        test_rul=np.asarray(test_rul, dtype=np.float64),
        name=name,
        synthetic=True,
    )
