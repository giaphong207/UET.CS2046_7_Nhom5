"""Pytest cho công thức MCC/F1-macro/F2 trong add_secondary_metrics.py, đối chiếu với scikit-learn."""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, fbeta_score, matthews_corrcoef

sys.path.insert(0, str(Path(__file__).parent))
from add_secondary_metrics import from_confusion  # noqa: E402


def _labels(tn, fp, fn, tp):
    y = np.array([0] * (tn + fp) + [1] * (fn + tp))
    p = np.array([0] * tn + [1] * fp + [0] * fn + [1] * tp)
    return y, p


def test_matches_sklearn_on_random_confusions():
    rng = np.random.default_rng(42)
    for _ in range(200):
        tn, fp, fn, tp = (int(x) for x in rng.integers(1, 400, 4))
        y, p = _labels(tn, fp, fn, tp)
        c = from_confusion(tn, fp, fn, tp)
        assert abs(c["mcc"] - matthews_corrcoef(y, p)) < 1e-12
        assert abs(c["f1_macro"] - f1_score(y, p, average="macro")) < 1e-12
        assert abs(c["f1"] - f1_score(y, p)) < 1e-12
        assert abs(c["f2"] - fbeta_score(y, p, beta=2)) < 1e-12


def test_degenerate_cases_do_not_divide_by_zero():
    assert from_confusion(10, 0, 5, 0)["mcc"] == 0.0           # không dự đoán dương nào
    assert from_confusion(0, 7, 0, 3)["mcc"] == 0.0            # không dự đoán âm nào
    assert from_confusion(5, 0, 0, 5)["mcc"] == 1.0            # hoàn hảo
