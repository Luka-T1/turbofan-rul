"""Loading NASA C-MAPSS turbofan files into plain numpy arrays.

Each raw row holds 26 whitespace-separated columns: unit id, cycle, 3 operational
settings and 21 sensor readings. Arrays returned here keep that layout, so the first
two columns are ``unit`` and ``cycle`` and the remaining 24 are channels.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

SUBSETS = ("FD001", "FD002", "FD003", "FD004")
N_SETTINGS = 3
N_SENSORS = 21
N_COLUMNS = 2 + N_SETTINGS + N_SENSORS
SENSOR_NAMES = tuple(f"s{i}" for i in range(1, N_SENSORS + 1))
DEFAULT_DATA_DIR = Path("data") / "CMAPSS"


@dataclass(frozen=True)
class Dataset:
    """A train/test split in C-MAPSS layout.

    ``train`` holds run-to-failure trajectories, ``test`` holds trajectories cut at an
    unknown point, and ``test_rul`` is the true remaining life at that cut for each test
    unit (ordered by unit id).
    """

    train: np.ndarray
    test: np.ndarray
    test_rul: np.ndarray
    name: str
    synthetic: bool = False


def _read_table(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Run `python scripts/download_data.py` first, "
            "or pass --synthetic to use the generated stand-in data."
        )
    arr = np.loadtxt(path, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != N_COLUMNS:
        raise ValueError(f"{path}: expected {N_COLUMNS} columns, got shape {arr.shape}")
    return arr


def load_cmapss(data_dir: str | Path = DEFAULT_DATA_DIR, subset: str = "FD001") -> Dataset:
    """Read ``train_<subset>.txt``, ``test_<subset>.txt`` and ``RUL_<subset>.txt``."""
    subset = subset.upper()
    if subset not in SUBSETS:
        raise ValueError(f"unknown subset {subset!r}; choose from {SUBSETS}")
    root = Path(data_dir)
    train = _read_table(root / f"train_{subset}.txt")
    test = _read_table(root / f"test_{subset}.txt")
    rul_path = root / f"RUL_{subset}.txt"
    if not rul_path.is_file():
        raise FileNotFoundError(f"{rul_path} not found")
    test_rul = np.loadtxt(rul_path, dtype=np.float64).reshape(-1)
    n_test_units = len(np.unique(test[:, 0]))
    if len(test_rul) != n_test_units:
        raise ValueError(f"RUL file has {len(test_rul)} rows but test set has {n_test_units} units")
    return Dataset(train=train, test=test, test_rul=test_rul, name=subset)


def split_units(arr: np.ndarray) -> list[np.ndarray]:
    """Split a C-MAPSS array into one sorted-by-cycle array per unit, in unit order."""
    units = np.unique(arr[:, 0])
    out = []
    for u in units:
        rows = arr[arr[:, 0] == u]
        out.append(rows[np.argsort(rows[:, 1], kind="stable")])
    return out
