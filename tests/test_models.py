import numpy as np
import torch

from turbofan_rul.models import RulCNN, make_baseline, predict_cnn
from turbofan_rul.preprocess import summarize_windows


def test_cnn_forward_shape_and_gradients():
    model = RulCNN(n_features=14, window=30)
    x = torch.randn(8, 30, 14)
    out = model(x)
    assert out.shape == (8,)
    out.sum().backward()
    assert all(p.grad is not None for p in model.parameters())


def test_cnn_forward_shape_other_sizes():
    assert RulCNN(n_features=5, window=17)(torch.randn(3, 17, 5)).shape == (3,)


def test_predict_cnn_clipped_to_valid_range():
    model = RulCNN(n_features=4, window=10)
    with torch.no_grad():
        model.head[-1].bias.fill_(1000.0)  # force absurd outputs
    pred = predict_cnn(model, np.random.default_rng(0).normal(size=(5, 10, 4)))
    assert pred.shape == (5,) and pred.max() <= 125 and pred.min() >= 0


def test_baselines_fit_and_predict_on_summarised_windows():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 12, 4))
    y = 60 + 30 * x[:, -1, 0]  # RUL driven by one feature
    for name in ("linear", "gbr"):
        model = make_baseline(name).fit(summarize_windows(x), y)
        pred = model.predict(summarize_windows(x))
        assert pred.shape == (200,)
        assert np.corrcoef(pred, y)[0, 1] > 0.9
