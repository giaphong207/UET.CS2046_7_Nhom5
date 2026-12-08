"""Pytest cho 2 sửa đổi theo S9/V4: (1) điều kiện thẳng hàng 3 lớp; (2) ablation tiền xử lý fold-local."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import b2_b3_pipeline as B  # noqa: E402

FEATS = [f"F{i}" for i in range(21)]


def _frames(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.integers(0, 3, (n, 21)).astype(float), columns=FEATS)
    y3 = np.where(rng.random(n) < 0.15, 2, np.where(rng.random(n) < 0.05, 1, 0))
    dfb = X.copy(); dfb.insert(0, "Diabetes_binary", (y3 == 2).astype(float))
    df3 = X.copy(); df3.insert(0, "Diabetes_012", y3.astype(float))
    return dfb, df3, y3


def test_alignment_accepts_S9_mapping():
    dfb, df3, y3 = _frames()
    assert (y3 == 1).any()                                   # có tiền đái tháo đường để phép thử có nghĩa
    ok, why, ct = B.check_3class_alignment(dfb, "Diabetes_binary", df3, "Diabetes_012")
    assert ok and not why
    assert int(ct.loc[1, 1]) == 0 and int(ct.loc[2, 0]) == 0 and int(ct.loc[0, 1]) == 0


def test_alignment_rejects_old_merged_rule():
    """Quy tắc cũ (> 0) sẽ chấp nhận file mà nhị phân gộp lớp 1+2; quy tắc đúng (== 2) phải từ chối."""
    dfb, df3, y3 = _frames()
    dfb["Diabetes_binary"] = (y3 > 0).astype(float)
    ok, why, _ = B.check_3class_alignment(dfb, "Diabetes_binary", df3, "Diabetes_012")
    assert not ok and any("== 2" in w for w in why)


@pytest.mark.parametrize("mutate", ["shuffle_rows", "swap_cols", "change_value", "drop_rows"])
def test_alignment_rejects_misaligned_features(mutate):
    dfb, df3, _ = _frames()
    if mutate == "shuffle_rows":
        df3 = df3.sample(frac=1.0, random_state=1).reset_index(drop=True)
    elif mutate == "swap_cols":
        cols = list(df3.columns); cols[1], cols[2] = cols[2], cols[1]; df3 = df3[cols]
    elif mutate == "change_value":
        df3.iloc[5, 3] += 1.0
    else:
        df3 = df3.iloc[:-1]
    ok, why, _ = B.check_3class_alignment(dfb, "Diabetes_binary", df3, "Diabetes_012")
    assert not ok and why


def test_variant_transform_semantics():
    X = np.array([[1, 1], [1, 1], [1, 1], [2, 2]], float)
    y = np.array([0, 1, 1, 0])
    Xd, yd, _ = B.variant_transform(X, y, dedup=True, noise="keep")
    assert len(yd) == 3                                       # (1,1,0) (1,1,1) (2,2,0): dedup theo CẢ hàng gồm nhãn
    Xm, ym, _ = B.variant_transform(X, y, dedup=False, noise="majority")
    assert len(ym) == 4 and list(ym[:3]) == [1, 1, 1]         # nhóm (1,1): 2 lần nhãn 1 vs 1 lần nhãn 0 -> 1


class _Spy:
    fit_sizes, pred_sizes = [], []

    def fit(self, X, y):
        _Spy.fit_sizes.append(len(y)); return self

    def predict_proba(self, X):
        _Spy.pred_sizes.append(len(X)); return np.column_stack([np.full(len(X), .5), np.linspace(0, 1, len(X))])


def test_ablation_is_fold_local_and_eval_fold_untouched(monkeypatch):
    rng = np.random.default_rng(3)
    base = rng.integers(0, 2, (200, 5)).astype(float)
    X = np.vstack([base, base[:100]])                          # 100 bản sao -> dedup phải có tác dụng
    y = rng.integers(0, 2, len(X))
    monkeypatch.setattr(B, "build_model", lambda *a, **k: _Spy())
    _Spy.fit_sizes, _Spy.pred_sizes = [], []
    B.cv_evaluate_variant(X, y, dedup=False, noise="keep")
    raw_fit = list(_Spy.fit_sizes)
    _Spy.fit_sizes, _Spy.pred_sizes = [], []
    r = B.cv_evaluate_variant(X, y, dedup=True, noise="keep")
    assert sum(_Spy.pred_sizes) == len(X)                      # mỗi mẫu được đánh giá đúng 1 lần, trên fold GỐC (không bị dedup)
    assert all(a < b for a, b in zip(_Spy.fit_sizes, raw_fit))  # dedup chỉ làm nhỏ phần TRAIN của fold
    assert r["n_train_used_mean"] < np.mean(raw_fit)
