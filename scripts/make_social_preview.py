"""Render docs/assets/social-preview.png (1280x640, dark #0d1117) with name and pitch."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BG = "#0d1117"
NAME = "turbofan-rul"
PITCH = "Remaining useful life prediction for turbofan engines on NASA C-MAPSS"
SUB = "linear / gradient boosting baselines  |  1D-CNN  |  RMSE + NASA score"


def render(out: Path) -> Path:
    fig = plt.figure(figsize=(12.8, 6.4), dpi=100, facecolor=BG)  # exactly 1280 x 640 px
    ax = fig.add_axes((0, 0, 1, 1), facecolor=BG)
    ax.set_xlim(0, 1280)
    ax.set_ylim(0, 640)
    ax.axis("off")

    # Stylised degradation curve: flat plateau at the RUL cap, then a linear fall to zero.
    x = np.linspace(80, 1200, 200)
    knee = 520
    y = np.where(x < knee, 190, 190 - (x - knee) * 190 / (1200 - knee)) + 70
    rng = np.random.default_rng(1)
    ax.plot(x, y, color="#2f81f7", lw=3, alpha=0.9)
    ax.scatter(x[::6], y[::6] + rng.normal(0, 7, len(x[::6])), s=14, color="#8b949e", alpha=0.6)

    ax.text(80, 520, NAME, color="#f0f6fc", fontsize=64, fontweight="bold", va="center")
    ax.text(80, 435, PITCH, color="#c9d1d9", fontsize=22, va="center")
    ax.text(80, 385, SUB, color="#8b949e", fontsize=16, va="center")
    fig.savefig(out, dpi=100, facecolor=BG)
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("docs/assets/social-preview.png"))
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print(render(args.out))


if __name__ == "__main__":
    main()
