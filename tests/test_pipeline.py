import importlib.util
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from turbofan_rul.cli import main
from turbofan_rul.train import RunConfig, evaluate_run, load_config, train_run


def test_end_to_end_cli_on_synthetic_data(tmp_path, capsys):
    run = tmp_path / "run"
    base = ["--synthetic"]
    assert main(["train", *base, "--epochs", "2", "--window", "15", "--out", str(run)]) == 0
    assert main(["evaluate", "--run", str(run)]) == 0
    assert main(["plot", "--run", str(run)]) == 0
    metrics = json.loads((run / "metrics.json").read_text())
    assert metrics["synthetic"] is True and "synthetic" in metrics["data_source"]
    assert set(metrics["metrics"]) == {"linear", "gbr", "cnn"}
    for m in metrics["metrics"].values():
        assert np.isfinite(m["rmse"]) and m["nasa_score"] >= 0
    assert (run / "predicted_vs_true.png").stat().st_size > 1000
    assert "SYNTHETIC" in capsys.readouterr().err


def test_baselines_beat_oracle_constant_on_synthetic(tmp_path):
    cfg = RunConfig(synthetic=True, models=["linear", "gbr"], window=15, epochs=1)
    train_run(cfg, tmp_path)
    res = evaluate_run(tmp_path)
    table = np.loadtxt(tmp_path / "predictions.csv", delimiter=",", skiprows=1)
    y_true = table[:, 0]
    const_rmse = float(np.sqrt(np.mean((y_true - y_true.mean()) ** 2)))  # oracle mean guess
    for name in ("linear", "gbr"):
        assert res["metrics"][name]["rmse"] < const_rmse


def test_config_roundtrip_restores_normalizer(tmp_path):
    cfg = RunConfig(synthetic=True, models=["linear"], window=12)
    train_run(cfg, tmp_path)
    loaded = load_config(tmp_path)
    assert loaded.window == 12 and loaded.synthetic is True
    assert loaded.sensor_idx and len(loaded.norm_mean) == len(loaded.sensor_idx)
    assert loaded.synthetic_units == (60, 30)


def test_unknown_model_name_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="unknown model"):
        train_run(RunConfig(synthetic=True, models=["svm"]), tmp_path)


def _load_download_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "download_data.py"
    spec = importlib.util.spec_from_file_location("download_data", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_download_script_extracts_only_expected_files(tmp_path):
    mod = _load_download_script()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name in mod.WANTED:
            zf.writestr(f"nested/{name}", "1 1 0\n")
        zf.writestr("../evil.txt", "nope")
    written = mod.extract(buf.getvalue(), tmp_path / "out")
    assert sorted(written) == sorted(mod.WANTED)
    assert not (tmp_path / "evil.txt").exists()
    assert "Saxena" in mod.CITATION and "Prognostics Data Repository" in mod.CITATION
