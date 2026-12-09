"""Command line interface: ``turbofan-rul train | evaluate | plot``."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .data import SUBSETS
from .models import ALL_MODELS
from .plotting import plot_predictions
from .train import DEFAULT_RUN_DIR, RunConfig, evaluate_run, train_run


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="turbofan-rul", description=__doc__)
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="fit baselines and the 1D-CNN on the training units")
    t.add_argument("--data-dir", default="data/CMAPSS", help="folder with the C-MAPSS txt files")
    t.add_argument("--subset", default="FD001", choices=SUBSETS)
    t.add_argument("--synthetic", action="store_true", help="use generated SYNTHETIC data")
    t.add_argument("--models", nargs="+", default=list(ALL_MODELS), choices=ALL_MODELS)
    t.add_argument("--window", type=int, default=30)
    t.add_argument("--cap", type=int, default=125, help="piecewise-linear RUL cap")
    t.add_argument("--epochs", type=int, default=40)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", default=str(DEFAULT_RUN_DIR), help="run directory for artifacts")

    e = sub.add_parser("evaluate", help="compute RMSE and NASA score on the test units")
    e.add_argument("--run", default=str(DEFAULT_RUN_DIR), help="run directory from `train`")

    g = sub.add_parser("plot", help="plot predicted vs true RUL")
    g.add_argument("--run", default=str(DEFAULT_RUN_DIR), help="run directory from `evaluate`")
    g.add_argument("--out", default=None, help="output png (default: <run>/predicted_vs_true.png)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "train":
        cfg = RunConfig(
            subset=args.subset, data_dir=args.data_dir, synthetic=args.synthetic,
            window=args.window, cap=args.cap, seed=args.seed, epochs=args.epochs,
            models=list(args.models),
        )  # fmt: skip
        if cfg.synthetic:
            print("NOTE: using SYNTHETIC data (generated, not NASA C-MAPSS).", file=sys.stderr)
        summary = train_run(cfg, args.out)
        print(
            f"trained {', '.join(cfg.models)} on {summary['train_windows']} windows "
            f"({summary['n_features']} features) -> {args.out}"
        )
    elif args.command == "evaluate":
        result = evaluate_run(args.run)
        print(f"data: {result['data_source']}  test units: {result['n_test_units']}")
        for name, m in result["metrics"].items():
            print(f"{name:>7}  RMSE {m['rmse']:7.2f}  NASA score {m['nasa_score']:10.1f}")
        print(json.dumps(result["metrics"]))
    elif args.command == "plot":
        print(plot_predictions(args.run, args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
