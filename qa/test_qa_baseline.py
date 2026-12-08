"""Test tự động cho qa_baseline.py bằng dữ liệu giả nhỏ (chạy: python -m pytest tests/ hoặc python tests/test_qa_baseline.py)."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

_here = Path(__file__).resolve().parent
SCRIPT = _here / "qa_baseline.py" if (_here / "qa_baseline.py").is_file() else _here.parent / "qa_baseline.py"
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
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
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
        # mặc định (protocol v1.0, chốt 25/11) là split của B
        code, res = run(t, df, ["--idx-dir", str(Path(t) / "b")])
        assert code == 0 and has(res, "PASS", "Trùng từng phần tử")
        # chạy với cách cũ của A thì idx của B phải FAIL
        code, res = run(t, df, ["--idx-dir", str(Path(t) / "b"), "--ref-method", "a"])
        assert code == 1 and has(res, "FAIL", "Trùng từng phần tử")


def test_a_idx_must_match_b_by_default():
    df = make_df(); y = df.Diabetes_binary.to_numpy()
    with tempfile.TemporaryDirectory() as t:
        tr, va, te = a_split(y)
        np.savez(Path(t) / "a.npz", train=tr, validation=va, test=te)
        # split cũ của A khác chuẩn của B -> FAIL; sửa theo B -> PASS
        code, res = run(t, df, ["--split-npz", str(Path(t) / "a.npz")])
        assert code == 1 and has(res, "FAIL", "Trùng từng phần tử")
        btr, bva, bte = b_split(y)
        np.savez(Path(t) / "a2.npz", train=btr, validation=bva, test=bte)
        code, res = run(t, df, ["--split-npz", str(Path(t) / "a2.npz")])
        assert code == 0 and has(res, "PASS", "Trùng từng phần tử")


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
        code, res = run(t, df, ["--idx-dir", str(Path(t) / "b"), "--ref-method", "b", "--c-metrics", str(Path(t) / "c_good.csv")])
        assert code == 0 and has(res, "PASS", "tính lại F2")
        code, res = run(t, df, ["--idx-dir", str(Path(t) / "b"), "--ref-method", "b", "--c-metrics", str(Path(t) / "c_bad.csv")])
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


def load_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("qa_baseline_mod", SCRIPT)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def test_best_threshold_tie_rule():
    m = load_module()
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.6, 0.7])  # mọi ngưỡng trong (0.2, 0.6] đều cho F2 = 1
    lo, f_lo, n = m.best_threshold(y, p, 2.0, "lowest")
    hi, f_hi, _ = m.best_threshold(y, p, 2.0, "highest")
    assert f_lo == f_hi == 1.0 and n > 1
    assert 0.2 < lo <= 0.21 and 0.59 <= hi <= 0.6 and lo < hi


def logistic_val_probs(df, parts):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X = df.drop(columns="Diabetes_binary"); y = df.Diabetes_binary.to_numpy()
    tr, va, _ = parts
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)).fit(X.iloc[tr], y[tr])
    return model.predict_proba(X.iloc[va])[:, 1], y[va]


def test_threshold_independent_check():
    m = load_module()
    df = make_df(); y = df.Diabetes_binary.to_numpy()
    parts = a_split(y)
    p, yv = logistic_val_probs(df, parts)
    thr, _, _ = m.best_threshold(yv, p, 2.0, "lowest")
    tp, fp, fn, tn = counts(yv, p, thr)
    ap = float(__import__("sklearn.metrics", fromlist=["x"]).average_precision_score(yv, p))
    base = dict(model="B1_logistic", split="val", AP=round(ap, 4), n_tp=tp, n_fp=fp, n_fn=fn, n_tn=tn,
                threshold_rule="thr_val_maxF2")
    good = pd.DataFrame([{**base, "threshold": round(thr, 4)}])
    wrong = pd.DataFrame([{**base, "threshold": 0.5}])  # ngưỡng không phải điểm tối ưu F2
    with tempfile.TemporaryDirectory() as t:
        np.savez(Path(t) / "a.npz", train=parts[0], validation=parts[1], test=parts[2])
        good.to_csv(Path(t) / "c_good.csv", index=False); wrong.to_csv(Path(t) / "c_wrong.csv", index=False)
        common = ["--split-npz", str(Path(t) / "a.npz"), "--ref-method", "a", "--rerun-lr"]
        code, res = run(t, df, common + ["--c-metrics", str(Path(t) / "c_good.csv")])
        assert has(res, "PASS", "ngưỡng tối ưu F2 trùng QA") and not has(res, "FAIL", "ngưỡng")
        code, res = run(t, df, common + ["--c-metrics", str(Path(t) / "c_wrong.csv")])
        assert code == 1 and has(res, "FAIL", "KHÔNG phải ngưỡng tối ưu F2")


def make_c_artifacts(tmp, tamper=False):
    """Tạo val npz + khóa + CSV nhất quán (hoặc bị sửa) theo đúng định dạng c_run_guard của C."""
    import hashlib
    from sklearn.metrics import average_precision_score
    m = load_module()
    rng = np.random.default_rng(5)
    yv = (rng.random(400) < 0.15).astype(int)
    p = np.clip(0.12 + 0.3 * yv + rng.normal(0, 0.15, 400), 0, 1)
    thr, _, _ = m.best_threshold(yv, p, 2.0, "lowest")
    tp, fp, fn, tn = counts(yv, p, thr)
    npz = Path(tmp) / "val_predictions_C.npz"
    np.savez_compressed(npz, idx_val=np.arange(400), y_val=yv, proba_B1_logistic=p)
    sha = m.array_sha(p)
    lock = {"models": {"B1_logistic": {"threshold": thr + (0.1 if tamper else 0.0), "val_scores_sha256": sha}},
            "val_predictions_file_sha256": hashlib.sha256(npz.read_bytes()).hexdigest()}
    (Path(tmp) / "lock.json").write_text(json.dumps(lock), encoding="utf-8")
    row = dict(model="B1_logistic", split="val", threshold_rule="thr_val_maxF2",
               AP=round(float(average_precision_score(yv, p)), 4), n_tp=tp, n_fp=fp, n_fn=fn, n_tn=tn)
    pd.DataFrame([row]).to_csv(Path(tmp) / "res.csv", index=False)
    return npz


def run_nodata(extra):
    with tempfile.TemporaryDirectory() as t:
        rep = Path(t) / "rep.json"
        p = subprocess.run([sys.executable, str(SCRIPT), "--report", str(rep)] + extra(t),
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        return p.returncode, json.loads(rep.read_text(encoding="utf-8"))["results"]


def test_c_artifacts_pass_and_tamper():
    for tamper, expect_code in ((False, 0), (True, 1)):
        with tempfile.TemporaryDirectory() as t:
            npz = make_c_artifacts(t, tamper)
            rep = Path(t) / "rep.json"
            p = subprocess.run([sys.executable, str(SCRIPT), "--report", str(rep), "--c-val-npz", str(npz),
                                "--c-lock", str(Path(t) / "lock.json"), "--c-results", str(Path(t) / "res.csv")],
                               capture_output=True, text=True, encoding="utf-8", errors="replace")
            res = json.loads(rep.read_text(encoding="utf-8"))["results"]
            assert p.returncode == expect_code, p.stdout
            assert has(res, "PASS", "SHA xác suất Validation khớp khóa")
            if tamper:
                assert has(res, "FAIL", "ngưỡng khóa KHÁC ngưỡng tối ưu")
            else:
                assert has(res, "PASS", "ngưỡng khóa là ngưỡng tối ưu F2")


def test_c_artifacts_sha_mismatch():
    with tempfile.TemporaryDirectory() as t:
        npz = make_c_artifacts(t)
        z = dict(np.load(npz)); z["proba_B1_logistic"] = z["proba_B1_logistic"] + 1e-6
        np.savez_compressed(npz, **z)  # xác suất bị sửa sau khi khóa
        rep = Path(t) / "rep.json"
        p = subprocess.run([sys.executable, str(SCRIPT), "--report", str(rep), "--c-val-npz", str(npz),
                            "--c-lock", str(Path(t) / "lock.json")], capture_output=True, text=True, encoding="utf-8", errors="replace")
        res = json.loads(rep.read_text(encoding="utf-8"))["results"]
        assert p.returncode == 1 and has(res, "FAIL", "SHA")


def test_b_val_file_without_data():
    rng = np.random.default_rng(6)
    tp, fp, fn, tn = 4400, 11000, 902, 21750  # tổng 38.052, dương 5.302
    f2 = 5 * tp / (5 * tp + 4 * fn + fp); f1 = 2 * tp / (2 * tp + fp + fn)
    base = dict(config="B1_logistic", model="logistic", threshold_rule="thr_val_maxF2", AP=0.4,
                n_tp=tp, n_fp=fp, n_fn=fn, n_tn=tn, f1_class1=round(f1, 4), f2_class1=round(f2, 4), threshold=0.1)
    with tempfile.TemporaryDirectory() as t:
        pd.DataFrame([base]).to_csv(Path(t) / "ok.csv", index=False)
        pd.DataFrame([{**base, "f2_class1": round(f2 + 0.05, 4)}]).to_csv(Path(t) / "bad.csv", index=False)
        for name, code in (("ok.csv", 0), ("bad.csv", 1)):
            rep = Path(t) / "rep.json"
            p = subprocess.run([sys.executable, str(SCRIPT), "--report", str(rep), "--b-val", str(Path(t) / name)],
                               capture_output=True, text=True, encoding="utf-8", errors="replace")
            res = json.loads(rep.read_text(encoding="utf-8"))["results"]
            assert p.returncode == code and has(res, "PASS", "cùng tập Validation chuẩn")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("OK", name)