"""Test tự động cho qa_baseline.py bằng dữ liệu giả nhỏ (chạy: python -m pytest tests/ hoặc python tests/test_qa_baseline.py)."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SCRIPT = Path(__file__).resolve().parent / "qa_baseline.py"
N = 3000
BIN = ["HighBP", "HighChol", "CholCheck", "Smoker", "Stroke", "HeartDiseaseorAttack", "PhysActivity",
       "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "DiffWalk", "Sex"]


def make_df(seed=0):
    rng = np.random.default_rng(seed)
    d = {c: rng.integers(0, 2, N) for c in BIN}
    d.update(GenHlth=rng.integers(1, 6, N), Age=rng.integers(1, 14, N), Education=rng.integers(1, 7, N),
             Income=rng.integers(1, 9, N), MentHlth=rng.integers(0, 31, N), PhysHlth=rng.integers(0, 31, N),
             BMI=rng.integers(15, 50, N))
    y = (rng.random(N) < 0.14).astype(int)
    df = pd.DataFrame(d)
    df.insert(0, "Diabetes_binary", y)
    return df


def run(tmp, df, extra):
    csv = Path(tmp) / "diabetes_binary_health_indicators_BRFSS2015.csv"
    df.to_csv(csv, index=False)
    rep = Path(tmp) / "rep.json"
    pos, dup = int(df.Diabetes_binary.sum()), int(df.duplicated().sum())
    cmd = [sys.executable, str(SCRIPT), "--data", str(csv), "--expect-rows", str(len(df)),
           "--expect-positives", str(pos), "--expect-duplicates", str(dup), "--report", str(rep)] + extra
    p = subprocess.run(cmd, capture_output=True, text=True)
    res = json.loads(rep.read_text(encoding="utf-8"))["results"]
    return p.returncode, res


def b_split(y):
    idx = np.arange(len(y))
    tr, tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=42)
    va, te = train_test_split(tmp, test_size=0.50, stratify=y[tmp], random_state=42)
    return tr, va, te


def a_split(y):
    n = int(round(len(y) * 0.15)); idx = np.arange(len(y))
    rem, te = train_test_split(idx, test_size=n, stratify=y, random_state=42)
    tr, va = train_test_split(rem, test_size=n, stratify=y[rem], random_state=42)
    return tr, va, te


def save_idx(dir_, parts):
    Path(dir_).mkdir(exist_ok=True)
    for name, v in zip(("train", "val", "test"), parts):
        np.save(Path(dir_) / f"idx_{name}.npy", v)


def has(res, status, text):
    return any(r["status"] == status and text in r["check"] for r in res)


def test_b_idx_pass_and_a_method_mismatch():
    df = make_df(); y = df.Diabetes_binary.to_numpy()
    with tempfile.TemporaryDirectory() as t:
        save_idx(Path(t) / "b", b_split(y))
        code, res = run(t, df, ["--idx-dir", str(Path(t) / "b")])
        assert code == 0 and has(res, "PASS", "Trùng từng phần tử")
        code, res = run(t, df, ["--idx-dir", str(Path(t) / "b"), "--ref-method", "a"])
        assert code == 1 and has(res, "FAIL", "Trùng từng phần tử")


def test_a_vs_b_compare():
    df = make_df(); y = df.Diabetes_binary.to_numpy()
    with tempfile.TemporaryDirectory() as t:
        save_idx(Path(t) / "b", b_split(y))
        tr, va, te = a_split(y)
        np.savez(Path(t) / "a.npz", train=tr, validation=va, test=te)
        code, res = run(t, df, ["--idx-dir", str(Path(t) / "b"), "--split-npz", str(Path(t) / "a.npz")])
        assert has(res, "FAIL", "Chỉ số của A trùng chỉ số của B")


def test_wrong_size_idx_fails():
    df = make_df(); y = df.Diabetes_binary.to_numpy()
    tr, va, te = b_split(y)
    with tempfile.TemporaryDirectory() as t:
        save_idx(Path(t) / "b", (tr[:-5], va, te))
        code, res = run(t, df, ["--idx-dir", str(Path(t) / "b")])
        assert code == 1 and has(res, "FAIL", "Tổng kích thước")


def counts(yv, p, thr):
    h = (p >= thr).astype(int)
    return (int(((h == 1) & (yv == 1)).sum()), int(((h == 1) & (yv == 0)).sum()),
            int(((h == 0) & (yv == 1)).sum()), int(((h == 0) & (yv == 0)).sum()))


def test_reported_fbeta_check():
    df = make_df(); y = df.Diabetes_binary.to_numpy()
    tr, va, te = b_split(y)
    yv = y[va]
    rng = np.random.default_rng(1)
    p = np.clip(0.1 + 0.3 * yv + rng.normal(0, 0.2, len(yv)), 0, 1)
    tp, fp, fn, tn = counts(yv, p, 0.2)
    f2 = 5 * tp / (5 * tp + 4 * fn + fp); f1 = 2 * tp / (2 * tp + fp + fn)
    from sklearn.metrics import average_precision_score
    ap = average_precision_score(yv, p)
    base = dict(model="B1_logistic", split="val", AP=round(ap, 4), n_tp=tp, n_fp=fp, n_fn=fn, n_tn=tn)
    good = pd.DataFrame([{**base, "f1_class1": round(f1, 4), "f2_class1": round(f2, 4)}])
    bad = pd.DataFrame([{**base, "f1_class1": round(f1, 4), "f2_class1": round(f2 + 0.05, 4)}])
    with tempfile.TemporaryDirectory() as t:
        save_idx(Path(t) / "b", (tr, va, te))
        good.to_csv(Path(t) / "c_good.csv", index=False); bad.to_csv(Path(t) / "c_bad.csv", index=False)
        code, res = run(t, df, ["--idx-dir", str(Path(t) / "b"), "--c-metrics", str(Path(t) / "c_good.csv")])
        assert code == 0 and has(res, "PASS", "tính lại F2")
        code, res = run(t, df, ["--idx-dir", str(Path(t) / "b"), "--c-metrics", str(Path(t) / "c_bad.csv")])
        assert code == 1 and has(res, "FAIL", "tính lại F2")


def test_b_test_npz_check():
    df = make_df(); y = df.Diabetes_binary.to_numpy()
    rng = np.random.default_rng(2)
    yt = (rng.random(500) < 0.14).astype(int)
    p = np.clip(0.1 + 0.3 * yt + rng.normal(0, 0.2, 500), 0, 1)
    tp, fp, fn, tn = counts(yt, p, 0.3)
    from sklearn.metrics import average_precision_score
    row = dict(AP=round(average_precision_score(yt, p), 4), threshold=0.3, n_tp=tp, n_fp=fp, n_fn=fn,
               n_tn=tn, model="primary", threshold_rule="thr_val_maxF2")
    with tempfile.TemporaryDirectory() as t:
        np.savez(Path(t) / "tp.npz", y_test=yt, proba_primary=p)
        pd.DataFrame([row]).to_csv(Path(t) / "f_ok.csv", index=False)
        pd.DataFrame([{**row, "n_tp": tp + 50, "n_fn": fn - 50}]).to_csv(Path(t) / "f_bad.csv", index=False)
        code, res = run(t, df, ["--b-npz", str(Path(t) / "tp.npz"), "--b-final", str(Path(t) / "f_ok.csv")])
        assert has(res, "PASS", "B test primary") and code == 0
        code, res = run(t, df, ["--b-npz", str(Path(t) / "tp.npz"), "--b-final", str(Path(t) / "f_bad.csv")])
        assert code == 1 and has(res, "FAIL", "B test primary")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("OK", name)