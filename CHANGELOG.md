# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-09

### Added
- C-MAPSS loader (FD001-FD004 file layout) and `scripts/download_data.py`, which fetches the
  public dataset and prints the NASA Prognostics Data Repository citation.
- Synthetic degradation generator (clearly labelled, used for tests and CI only).
- Pipeline: constant-sensor removal, train-only standardisation, sliding windows, and a
  piecewise-linear RUL cap of 125 cycles.
- Models: linear regression and histogram gradient boosting (scikit-learn) on summarised
  windows, plus a small PyTorch 1D-CNN (CPU).
- Metrics: RMSE and the NASA asymmetric score.
- CLI: `turbofan-rul train | evaluate | plot`.
- Predicted-vs-true RUL plot, test suite that runs offline, ruff config, and GitHub Actions CI
  on Python 3.10-3.12 with CPU torch.
- `scripts/make_social_preview.py` for the 1280x640 repository social preview.

[0.1.0]: https://github.com/Luka-T1/turbofan-rul/releases/tag/v0.1.0
