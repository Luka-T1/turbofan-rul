import math

import numpy as np

from turbofan_rul.metrics import nasa_score, rmse


def test_rmse_known_value():
    assert rmse(np.array([0.0, 0.0]), np.array([3.0, 4.0])) == math.sqrt(12.5)
    assert rmse(np.array([5.0]), np.array([5.0])) == 0.0


def test_nasa_score_formula_matches_paper():
    # d = pred - true; early (d<0): exp(-d/13)-1, late (d>=0): exp(d/10)-1
    assert nasa_score(np.array([50.0]), np.array([37.0])) == math.exp(1) - 1  # d = -13
    assert nasa_score(np.array([50.0]), np.array([60.0])) == math.exp(1) - 1  # d = +10
    assert nasa_score(np.array([50.0]), np.array([50.0])) == 0.0


def test_nasa_score_penalises_late_more_than_early():
    assert nasa_score(np.array([50.0]), np.array([60.0])) > nasa_score(
        np.array([50.0]), np.array([40.0])
    )


def test_nasa_score_is_a_sum_over_units():
    t = np.array([50.0, 80.0])
    p = np.array([45.0, 90.0])
    assert math.isclose(nasa_score(t, p), nasa_score(t[:1], p[:1]) + nasa_score(t[1:], p[1:]))
