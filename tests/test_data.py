import numpy as np
import pytest

from turbofan_rul.data import N_COLUMNS, load_cmapss, split_units
from turbofan_rul.synthetic import generate_synthetic


def test_synthetic_layout_and_label(synth):
    assert synth.synthetic is True
    assert synth.train.shape[1] == N_COLUMNS == 26
    assert synth.test.shape[1] == N_COLUMNS
    assert len(synth.test_rul) == len(np.unique(synth.test[:, 0]))
    assert np.all(synth.test_rul >= 1)


def test_synthetic_is_deterministic():
    a = generate_synthetic(5, 3, seed=7)
    b = generate_synthetic(5, 3, seed=7)
    c = generate_synthetic(5, 3, seed=8)
    assert np.array_equal(a.train, b.train)
    assert not np.array_equal(a.train, c.train)


def test_split_units_sorted_by_cycle(synth):
    shuffled = synth.train[np.random.default_rng(0).permutation(len(synth.train))]
    units = split_units(shuffled)
    assert len(units) == 12
    for u in units:
        assert np.all(np.diff(u[:, 1]) == 1)


def test_load_cmapss_roundtrip(tmp_path, synth):
    np.savetxt(tmp_path / "train_FD001.txt", synth.train)
    np.savetxt(tmp_path / "test_FD001.txt", synth.test)
    np.savetxt(tmp_path / "RUL_FD001.txt", synth.test_rul)
    ds = load_cmapss(tmp_path, "fd001")
    assert ds.name == "FD001" and not ds.synthetic
    assert np.allclose(ds.train, synth.train)
    assert np.allclose(ds.test_rul, synth.test_rul)


def test_load_cmapss_missing_files_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_data"):
        load_cmapss(tmp_path, "FD001")


def test_load_cmapss_rejects_unknown_subset(tmp_path):
    with pytest.raises(ValueError, match="unknown subset"):
        load_cmapss(tmp_path, "FD999")
