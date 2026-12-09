import pytest

from turbofan_rul.synthetic import generate_synthetic


@pytest.fixture(scope="session")
def synth():
    """Small SYNTHETIC dataset shared across tests (no network, no files)."""
    return generate_synthetic(n_train_units=12, n_test_units=8, seed=3)
