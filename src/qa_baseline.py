"""qa_baseline.py - D3: QA chéo độc lập cho dữ liệu, chỉ số chia tập và kết quả baseline.

Script KHÔNG import code của A, B hay C. Chỉ dùng numpy, pandas, scikit-learn.

Kiểm tra:
  1. Dữ liệu gốc: SHA-256, 253.680 x 22, số mẫu dương, 0 missing, số dòng trùng, miền giá trị.
  2. Chỉ số chia tập (file của A hoặc idx của B): rời nhau, phủ đủ, đúng kích thước,
     phân tầng, và trùng từng phần tử với phép chia chuẩn seed 42 (70/15/15).
  3. Vector đặc trưng dùng chung giữa các tập (chỉ thống kê, không xóa gì).
  4. Kết quả đã báo cáo của A và C trên Validation: cùng split chưa (tổng ma trận nhầm lẫn,
     số mẫu dương), AP của Dummy bằng tỷ lệ dương, độ lệch AP giữa A và C.
  5. (Tùy chọn) Tự chạy lại Dummy, Logistic Regression, Random Forest để đối chiếu.

Ví dụ:
  python qa_baseline.py --data data/diabetes_binary_health_indicators_BRFSS2015.csv \\
      --split-npz results/a4_full_001/split_indices.npz \\
      --a-metrics results/a4_full_001/validation_metrics.csv \\
      --c-metrics results_C_baseline_none.csv --rerun-lr

  python qa_baseline.py --data ... --idx-dir <thu_muc_idx_cua_B>     # kiểm idx của B

Mã thoát: 0 nếu không có mục FAIL, 1 nếu có.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "Diabetes_binary"
SEED = 42
FILE_NAME = "diabetes_binary_health_indicators_BRFSS2015.csv"
BINARY = ["HighBP", "HighChol", "CholCheck", "Smoker", "Stroke", "HeartDiseaseorAttack",
          "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare",
          "NoDocbcCost", "DiffWalk", "Sex"]
RANGES = {"GenHlth": (1, 5), "Age": (1, 13), "Education": (1, 6), "Income": (1, 8),
          "MentHlth": (0, 30), "PhysHlth": (0, 30)}
SPLIT_NAMES = ("train", "validation", "test")

RESULTS = []


def record(status, check, detail=""):
    """status: PASS | WARN | FAIL | INFO"""
    RESULTS.append({"status": status, "check": check, "detail": detail})
    print(f"[{status:<4}] {check}" + (f": {detail}" if detail else ""))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


# --------------------------------------------------------------------------- 1. Dữ liệu
def check_data(args):
    path = Path(args.data)
    if not path.is_file():
        record("FAIL", "Tìm file dữ liệu", f"Không thấy {path}")
        return None
    if path.name != FILE_NAME:
        record("WARN", "Tên file dữ liệu", f"{path.name} (chuẩn: {FILE_NAME})")
    sha = sha256_file(path)
    if args.expect_sha:
        record("PASS" if sha.lower() == args.expect_sha.lower() else "FAIL",
               "SHA-256 khớp README", sha)
    else:
        record("INFO", "SHA-256 (dán vào README)", sha)

    df = pd.read_csv(path)
    ok_shape = df.shape == (args.expect_rows, 22)
    record("PASS" if ok_shape else "FAIL", "Kích thước", f"{df.shape} (chuẩn: ({args.expect_rows}, 22))")
    if TARGET not in df.columns:
        record("FAIL", "Cột nhãn", f"Thiếu {TARGET}")
        return None
    y = df[TARGET].to_numpy()
    record("PASS" if set(np.unique(y)) == {0, 1} else "FAIL", "Nhãn chỉ gồm 0 và 1")
    pos = int(y.sum())
    record("PASS" if pos == args.expect_positives else "FAIL",
           "Số mẫu dương", f"{pos:,} (chuẩn: {args.expect_positives:,}); tỷ lệ {pos / len(y):.4%}")
    miss = int(df.isna().sum().sum())
    record("PASS" if miss == 0 else "FAIL", "Missing values", str(miss))
    dup = int(df.duplicated().sum())
    record("PASS" if dup == args.expect_duplicates else "FAIL",
           "Số dòng trùng hoàn toàn (chỉ thống kê, không xóa)", f"{dup:,} (chuẩn: {args.expect_duplicates:,})")

    feat = df.drop(columns=TARGET)
    errors = []
    for c in BINARY:
        if c in feat and not feat[c].isin([0, 1]).all():
            errors.append(f"{c} ngoài 0/1")
    for c, (lo, hi) in RANGES.items():
        if c in feat and (not feat[c].between(lo, hi).all() or (feat[c] % 1 != 0).any()):
            errors.append(f"{c} ngoài miền {lo}..{hi} hoặc không nguyên")
    if "BMI" in feat and (feat["BMI"] <= 0).any():
        errors.append("BMI <= 0")
    if feat.shape[1] != 21:
        errors.append(f"số đặc trưng = {feat.shape[1]}")
    record("PASS" if not errors else "FAIL", "Miền giá trị đặc trưng", "; ".join(errors))
    return feat, pd.Series(y)


# --------------------------------------------------------------------------- 2. Chia tập
def reference_splits(y):
    """Phép chia chuẩn của nhóm: stratified 70/15/15, seed 42, kích thước round(0.15*N)."""
    from sklearn.model_selection import train_test_split
    y = np.asarray(y)
    idx = np.arange(len(y))
    n_test = int(round(len(y) * 0.15))
    n_val = int(round(len(y) * 0.15))
    remain, test = train_test_split(idx, test_size=n_test, random_state=SEED, stratify=y)
    train, val = train_test_split(remain, test_size=n_val, random_state=SEED, stratify=y[remain])
    return {"train": np.sort(train), "validation": np.sort(val), "test": np.sort(test)}


def load_splits(args):
    if args.split_npz:
        with np.load(args.split_npz, allow_pickle=False) as arc:
            return {k: arc[k] for k in arc.files}, args.split_npz
    if args.idx_dir:
        root = Path(args.idx_dir)
        out = {}
        for name, options in (("train", ("idx_train.npy",)),
                              ("validation", ("idx_val.npy", "idx_validation.npy")),
                              ("test", ("idx_test.npy",))):
            found = next((root / o for o in options if (root / o).is_file()), None)
            if found is None:
                record("FAIL", f"Tìm idx {name}", f"Không thấy {options} trong {root}")
                return None, str(root)
            out[name] = np.load(found, allow_pickle=False)
        return out, str(root)
    return None, None


def check_splits(splits, source, y, X):
    n = len(y)
    if set(splits) != set(SPLIT_NAMES):
        record("FAIL", "Tên các tập chia", f"{sorted(splits)} (chuẩn: {SPLIT_NAMES})")
        return None
    sizes = {k: len(v) for k, v in splits.items()}
    total = sum(sizes.values())
    record("PASS" if total == n else "FAIL", "Tổng kích thước ba tập = số dòng dữ liệu",
           f"{sizes} tổng {total:,} (dữ liệu {n:,}); nguồn {source}")
    if total != n:
        record("FAIL", "Idx dùng khác dữ liệu gốc",
               "Nhiều khả năng idx tạo từ dữ liệu đã bị xóa dòng/sửa nhãn; không dùng chung được với bản chuẩn")
        return None
    allv = np.concatenate([splits[k] for k in SPLIT_NAMES])
    in_bounds = bool(allv.min() >= 0 and allv.max() < n)
    exhaustive = in_bounds and np.array_equal(np.sort(allv), np.arange(n))
    record("PASS" if exhaustive else "FAIL", "Ba tập rời nhau và phủ đủ 0..N-1")
    if not exhaustive:
        return None
    ref = reference_splits(y)
    ref_sizes = {k: len(v) for k, v in ref.items()}
    record("PASS" if sizes == ref_sizes else "FAIL", "Kích thước đúng 70/15/15",
           f"{sizes} (chuẩn {ref_sizes})")
    same = all(np.array_equal(np.sort(splits[k]), ref[k]) for k in SPLIT_NAMES)
    record("PASS" if same else "FAIL", "Trùng từng phần tử với phép chia chuẩn seed 42")
    prev = float(np.mean(y))
    for k in SPLIT_NAMES:
        frac = float(np.mean(np.asarray(y)[splits[k]]))
        record("PASS" if abs(frac - prev) < 0.001 else "WARN", f"Phân tầng ({k})",
               f"tỷ lệ dương {frac:.4%} (toàn bộ {prev:.4%})")

    # thống kê vector dùng chung giữa các tập (chỉ để biết, không xóa gì)
    hashes = pd.util.hash_pandas_object(X, index=False).to_numpy()
    sets = {k: set(hashes[splits[k]]) for k in SPLIT_NAMES}
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        record("INFO", f"Vector đặc trưng chung {a}/{b}", f"{len(sets[a] & sets[b]):,} vector")
    return splits


# --------------------------------------------------------------------------- 4. Kết quả đã báo cáo
def load_reported(path, label):
    df = pd.read_csv(path)
    ap_col = next((c for c in ("average_precision", "AP") if c in df.columns), None)
    cols = {"tp": ("tp", "n_tp"), "fp": ("fp", "n_fp"), "fn": ("fn", "n_fn"), "tn": ("tn", "n_tn")}
    pick = {}
    for key, options in cols.items():
        pick[key] = next((c for c in options if c in df.columns), None)
    if ap_col is None or any(v is None for v in pick.values()) or "model" not in df or "split" not in df:
        record("FAIL", f"Đọc kết quả {label}", f"Thiếu cột cần thiết trong {path}")
        return None, False
    has_test = bool((df["split"].astype(str).str.lower() == "test").any())
    rows = {}
    val = df[df["split"].astype(str).str.lower().isin(("val", "validation"))]
    for _, r in val.iterrows():
        key = str(r["model"]).split("_")[0]  # B0_dummy -> B0
        if key in ("B0", "B1", "B2", "B3"):
            rows[key] = dict(ap=float(r[ap_col]), tp=int(r[pick["tp"]]), fp=int(r[pick["fp"]]),
                             fn=int(r[pick["fn"]]), tn=int(r[pick["tn"]]))
    return rows, has_test


def check_reported(rows, label, y, splits):
    if rows is None:
        return
    yv = np.asarray(y)[splits["validation"]]
    n_val, pos_val = len(yv), int(yv.sum())
    for key, r in rows.items():
        n = r["tp"] + r["fp"] + r["fn"] + r["tn"]
        pos = r["tp"] + r["fn"]
        if n == n_val and pos == pos_val:
            record("PASS", f"{label} {key}: cùng tập Validation chuẩn", f"n={n:,}, dương={pos:,}")
        else:
            record("FAIL", f"{label} {key}: KHÁC tập Validation chuẩn",
                   f"n={n:,} (chuẩn {n_val:,}), dương={pos:,} (chuẩn {pos_val:,}); số liệu không so sánh được")
    if "B0" in rows:
        expect = pos_val / n_val
        diff = abs(rows["B0"]["ap"] - expect)
        record("PASS" if diff < 1e-3 else "FAIL", f"{label} B0: AP Dummy = tỷ lệ dương Validation",
               f"AP {rows['B0']['ap']:.4f} (kỳ vọng {expect:.4f})")


def compare_ac(a, c, tol):
    for key in ("B0", "B1", "B2"):
        if key in a and key in c:
            d = abs(a[key]["ap"] - c[key]["ap"])
            status = "PASS" if d <= tol else ("WARN" if d <= 5 * tol else "FAIL")
            record(status, f"So A với C, AP Validation {key}",
                   f"A {a[key]['ap']:.4f} / C {c[key]['ap']:.4f} / lệch {d:.4f} (dung sai {tol})")
        else:
            record("INFO", f"So A với C, AP Validation {key}", "thiếu ở một trong hai bên")


# --------------------------------------------------------------------------- 5. Chạy lại độc lập
def rerun(args, X, y, splits, a, c):
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    Xtr, ytr = X.iloc[splits["train"]], np.asarray(y)[splits["train"]]
    Xva, yva = X.iloc[splits["validation"]], np.asarray(y)[splits["validation"]]

    dummy = DummyClassifier(strategy="prior").fit(Xtr, ytr)
    record("INFO", "Chạy lại B0 (Dummy)",
           f"AP Validation {average_precision_score(yva, dummy.predict_proba(Xva)[:, 1]):.4f}")

    models = {}
    if args.rerun_lr:
        models["B1"] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED))
    if args.rerun_rf:
        n_est, depth = args.rerun_rf.split(",")
        models["B2"] = RandomForestClassifier(
            n_estimators=int(n_est), max_depth=(None if depth.lower() == "none" else int(depth)),
            n_jobs=-1, random_state=SEED)
    for key, model in models.items():
        model.fit(Xtr, ytr)
        ap = float(average_precision_score(yva, model.predict_proba(Xva)[:, 1]))
        tol = args.tol if key == "B1" else 5 * args.tol  # RF phụ thuộc siêu tham số
        for label, rep in (("A", a), ("C", c)):
            if rep and key in rep:
                d = abs(ap - rep[key]["ap"])
                status = "PASS" if d <= tol else ("WARN" if d <= 5 * tol else "FAIL")
                record(status, f"Chạy lại {key} so với {label}",
                       f"QA {ap:.4f} / {label} {rep[key]['ap']:.4f} / lệch {d:.4f} (dung sai {tol})")
        if not any(rep and key in rep for rep in (a, c)):
            record("INFO", f"Chạy lại {key}", f"AP Validation {ap:.4f} (không có số báo cáo để so)")


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="đường dẫn file CSV gốc")
    ap.add_argument("--split-npz", help="split_indices.npz của A (khóa train/validation/test)")
    ap.add_argument("--idx-dir", help="thư mục chứa idx_train.npy, idx_val.npy, idx_test.npy của B")
    ap.add_argument("--a-metrics", help="validation_metrics.csv của A")
    ap.add_argument("--c-metrics", help="results_C_baseline_none.csv của C")
    ap.add_argument("--tol", type=float, default=0.002, help="dung sai AP giữa hai bên (mặc định 0.002)")
    ap.add_argument("--rerun-lr", action="store_true", help="tự chạy lại Logistic Regression và so AP")
    ap.add_argument("--rerun-rf", metavar="N,DEPTH", help="tự chạy lại Random Forest, ví dụ 300,12 hoặc 300,none")
    ap.add_argument("--expect-sha", help="SHA-256 ghi trong README")
    ap.add_argument("--expect-rows", type=int, default=253680)
    ap.add_argument("--expect-positives", type=int, default=35346)
    ap.add_argument("--expect-duplicates", type=int, default=24206)
    ap.add_argument("--report", default=None, help="file JSON báo cáo (mặc định docs/qa_baseline_report.json)")
    args = ap.parse_args()

    loaded = check_data(args)
    splits, a_rows, c_rows = None, None, None
    if loaded is not None:
        X, y = loaded
        raw, source = load_splits(args)
        if raw is not None:
            splits = check_splits(raw, source, y, X)
        else:
            record("INFO", "Kiểm tra chia tập", "Bỏ qua: không có --split-npz hoặc --idx-dir")
        if splits is not None:
            if args.a_metrics:
                a_rows, _ = load_reported(args.a_metrics, "A")
                check_reported(a_rows, "A", y, splits)
            if args.c_metrics:
                c_rows, c_has_test = load_reported(args.c_metrics, "C")
                check_reported(c_rows, "C", y, splits)
                if c_has_test:
                    record("WARN", "C đã chấm Test", "Kết quả C có hàng split=test: kiểm tra sổ chạy (Test chỉ được chấm một lần)")
            if a_rows and c_rows:
                compare_ac(a_rows, c_rows, args.tol)
            if args.rerun_lr or args.rerun_rf:
                rerun(args, X, y, splits, a_rows, c_rows)
        elif raw is not None:
            record("INFO", "Bỏ qua so sánh kết quả", "vì chia tập không hợp lệ")

    counts = {s: sum(1 for r in RESULTS if r["status"] == s) for s in ("PASS", "WARN", "FAIL", "INFO")}
    print("\nTổng kết:", counts)
    report = Path(args.report) if args.report else (Path("docs") / "qa_baseline_report.json"
                                                    if Path("docs").is_dir() else Path("qa_baseline_report.json"))
    report.write_text(json.dumps({"summary": counts, "results": RESULTS}, indent=2, ensure_ascii=False),
                      encoding="utf-8")
    print("Đã ghi báo cáo:", report)
    sys.exit(1 if counts["FAIL"] else 0)


if __name__ == "__main__":
    main()