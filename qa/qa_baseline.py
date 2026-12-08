"""qa_baseline.py (v0.4) - D3: QA chéo độc lập cho dữ liệu, chỉ số chia tập và kết quả baseline.

Script KHÔNG import code của A, B hay C. Chỉ dùng numpy, pandas, scikit-learn (thêm xgboost nếu dùng --rerun-xgb).

Kiểm tra:
  1. Dữ liệu gốc: SHA-256, 253.680 x 22, số mẫu dương, 0 missing, số dòng trùng, miền giá trị.
  2. Chỉ số chia tập (file của A hoặc idx của B): rời nhau, phủ đủ, đúng kích thước,
     phân tầng, và trùng từng phần tử với phép chia chuẩn seed 42 (70/15/15).
  3. Vector đặc trưng dùng chung giữa các tập (chỉ thống kê, không xóa gì).
  4. Kết quả đã báo cáo của A và C trên Validation: cùng split chưa (tổng ma trận nhầm lẫn,
     số mẫu dương), AP của Dummy bằng tỷ lệ dương, độ lệch AP giữa A và C, và tính lại
     F1/F2 từ tp/fp/fn để so với số báo cáo.
  5. (Tùy chọn) Tự chạy lại Dummy, Logistic Regression, Random Forest để đối chiếu.
  6. (Tùy chọn) Kiểm số TEST của B: tính lại ma trận nhầm lẫn và AP từ test_predictions.npz.
  7. Kiểm ĐỘC LẬP việc chọn ngưỡng (khi có --rerun-*): từ xác suất Validation do script tự chạy
     lại, chọn ngưỡng tối ưu theo --beta (mặc định 2 = F2, theo protocol v1.0) trên lưới 199 mức
     linspace(0.01, 0.99), hòa -> --tie (mặc định lowest = ngưỡng nhỏ nhất), rồi so với ngưỡng
     A/C/B đã báo cáo và kiểm ngưỡng báo cáo có nằm trên lưới không.
  8. Kiểm file xác suất của C (--c-val-npz, --c-test-npz, --c-lock): SHA từng mảng xác suất so với
     c_locked_config.json, tính lại AP, ngưỡng F2 tối ưu (từ chính xác suất của C, không chạy lại
     mô hình), ma trận nhầm lẫn so với CSV (--c-results), và idx khớp split chuẩn (cần --data).
  9. Kiểm val_metrics.csv của B (--b-val): cùng tập Validation chuẩn, tính lại F1/F2, so AP với C.

Phép chia chuẩn mặc định (--ref-method b, theo protocol v1.0, chốt 25/11/2026) là của B:
train_test_split(test_size=0.30) rồi chia đôi phần còn lại, stratify, seed 42 (B, C, B4 đều dùng).
--ref-method a là cách cũ của A (tách test trước, kích thước round(0.15*N)); hai cách cho cùng
kích thước nhưng khác phần tử, nên split_indices.npz của A phải được sinh theo cách của B.
Nếu truyền cả --split-npz (A) và --idx-dir (B), script còn
so hai bộ chỉ số với nhau.

Ví dụ:
  python qa_baseline.py --data data/diabetes_binary_health_indicators_BRFSS2015.csv \\
      --split-npz results/a4_full_001/split_indices.npz \\
      --a-metrics results/a4_full_001/validation_metrics.csv \\
      --c-metrics results_C_baseline_none.csv --rerun-lr

  python qa_baseline.py --data ... --idx-dir <thu_muc_idx_cua_B>     # kiểm idx của B (split chuẩn)
  python qa_baseline.py --data ... --split-npz <npz_A>               # kiểm split_indices.npz của A (phải khớp B)
  python qa_baseline.py --data ... --split-npz data/split_indices.npz --c-metrics <C.csv> \\
      --rerun-lr --rerun-rf 300,12 --rerun-xgb 160,4,0.08   # tự chạy lại + kiểm ngưỡng F2
  python qa_baseline.py --data ... --idx-dir <idx_B> --split-npz <npz_A>   # A có trùng B không
  python qa_baseline.py --data ... --idx-dir <idx_B> --b-npz test_predictions.npz \\
      --b-final final_test_metrics.csv                                  # kiểm số TEST của B
  python qa_baseline.py --data ... --idx-dir <idx_B> --b-val val_metrics.csv \\
      --c-metrics <C.csv> --rerun-xgb 150,4,0.1                         # kiểm Validation của B
  python qa_baseline.py --data ... --c-val-npz val_predictions_C.npz --c-lock c_locked_config.json \\
      --c-results results_C_baseline_none.csv --c-test-npz test_predictions_C_baseline.npz
                                                                        # kiểm file xác suất + khóa của C

Mã thoát: 0 nếu không có mục FAIL, 1 nếu có.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Trên Windows, khi đầu ra bị chuyển qua pipe (ví dụ pytest chạy script con) Python dùng bảng mã cp1252
# và lỗi với tiếng Việt. Ép UTF-8 khi không phải terminal.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure") and not _stream.isatty():
        _stream.reconfigure(encoding="utf-8", errors="replace")

TARGET = "Diabetes_binary"
SEED = 42
FILE_NAME = "diabetes_binary_health_indicators_BRFSS2015.csv"
BINARY = ["HighBP", "HighChol", "CholCheck", "Smoker", "Stroke", "HeartDiseaseorAttack",
          "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare",
          "NoDocbcCost", "DiffWalk", "Sex"]
RANGES = {"GenHlth": (1, 5), "Age": (1, 13), "Education": (1, 6), "Income": (1, 8),
          "MentHlth": (0, 30), "PhysHlth": (0, 30)}
SPLIT_NAMES = ("train", "validation", "test")
EXPECT_VAL = (38052, 5302)  # cỡ và số dương chuẩn của Validation (split seed 42, 253.680 dòng)
THR_GRID = np.linspace(0.01, 0.99, 199)  # lưới ngưỡng chuẩn của nhóm (199 mức)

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


def array_sha(a):
    """Cùng cách băm với c_run_guard.array_sha của C: dtype + shape + bytes."""
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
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
def reference_splits(y, method="b"):
    """Phép chia chuẩn của nhóm. method "b": cách của B/C/B4 (test_size 0.30 rồi chia đôi);
    method "a": cách của A (tách test trước, kích thước round(0.15*N))."""
    from sklearn.model_selection import train_test_split
    y = np.asarray(y)
    idx = np.arange(len(y))
    if method == "a":
        n = int(round(len(y) * 0.15))
        remain, test = train_test_split(idx, test_size=n, random_state=SEED, stratify=y)
        train, val = train_test_split(remain, test_size=n, random_state=SEED, stratify=y[remain])
    else:
        train, tmp = train_test_split(idx, test_size=0.30, random_state=SEED, stratify=y)
        val, test = train_test_split(tmp, test_size=0.50, random_state=SEED, stratify=y[tmp])
    return {"train": np.sort(train), "validation": np.sort(val), "test": np.sort(test)}


def load_splits(args):
    """Trả về danh sách (dict ba tập, nguồn). Có thể có cả file của A và idx của B."""
    out = []
    if args.split_npz:
        with np.load(args.split_npz, allow_pickle=False) as arc:
            out.append(({k: arc[k] for k in arc.files}, f"A:{args.split_npz}"))
    if args.idx_dir:
        root = Path(args.idx_dir)
        got = {}
        for name, options in (("train", ("idx_train.npy",)),
                              ("validation", ("idx_val.npy", "idx_validation.npy")),
                              ("test", ("idx_test.npy",))):
            found = next((root / o for o in options if (root / o).is_file()), None)
            if found is None:
                record("FAIL", f"Tìm idx {name}", f"Không thấy {options} trong {root}")
                got = None
                break
            got[name] = np.load(found, allow_pickle=False)
        if got is not None:
            out.append((got, f"B:{root}"))
    return out


def check_splits(splits, source, y, X, method="b"):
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
    ref = reference_splits(y, method)
    ref_sizes = {k: len(v) for k, v in ref.items()}
    record("PASS" if sizes == ref_sizes else "FAIL", "Kích thước đúng 70/15/15",
           f"{sizes} (chuẩn {ref_sizes})")
    same = all(np.array_equal(np.sort(splits[k]), ref[k]) for k in SPLIT_NAMES)
    record("PASS" if same else "FAIL", f"Trùng từng phần tử với phép chia chuẩn seed 42 (cách {method.upper()})",
           "" if same else f"{source} khác phép chia chuẩn; nếu hợp lệ về kích thước thì có thể chỉ khác cách chia (thử --ref-method a/b; chuẩn của nhóm là b)")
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
    if ap_col is None or any(v is None for v in pick.values()) or "model" not in df:
        record("FAIL", f"Đọc kết quả {label}", f"Thiếu cột cần thiết trong {path}")
        return None, False
    if "split" not in df:  # ví dụ val_metrics.csv của B: chỉ có Validation
        df = df.assign(split="val")
    has_test = bool((df["split"].astype(str).str.lower() == "test").any())
    thr_col = next((c for c in ("threshold", "thr", "thr_val") if c in df.columns), None)
    rule_col = next((c for c in ("threshold_rule", "rule") if c in df.columns), None)
    rows = {}
    val = df[df["split"].astype(str).str.lower().isin(("val", "validation"))]
    for _, r in val.iterrows():
        cfg = str(r["config"]) if "config" in df.columns else str(r["model"])
        key = cfg.split("_")[0]  # B0_dummy -> B0
        if key == "A1":
            key = cfg  # A1_xgboost và A1_stacking là hai mô hình khác nhau
        if key in ("B0", "B1", "B1b", "B2", "B3") or key.startswith("A1_"):
            rule = str(r[rule_col]).lower() if rule_col else ""
            chosen = (not rule_col) or ("val" in rule) or ("max" in rule)  # hàng dùng ngưỡng chọn trên Validation
            if key in rows and rows[key]["chosen"] and not chosen:
                continue
            rows[key] = dict(ap=float(r[ap_col]), tp=int(r[pick["tp"]]), fp=int(r[pick["fp"]]),
                             fn=int(r[pick["fn"]]), tn=int(r[pick["tn"]]), chosen=chosen,
                             thr=(float(r[thr_col]) if thr_col and pd.notna(r[thr_col]) else None),
                             f1=(float(r["f1_class1"]) if "f1_class1" in df.columns else None),
                             f2=(float(r["f2_class1"]) if "f2_class1" in df.columns else None))
    return rows, has_test


def check_reported(rows, label, y, splits):
    if rows is None:
        return
    if y is None or splits is None:  # chưa có dữ liệu gốc: dùng số chuẩn của Validation (15% x 253.680)
        n_val, pos_val = EXPECT_VAL
    else:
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
    for key, r in rows.items():
        for name, beta, rep in (("F1", 1.0, r.get("f1")), ("F2", 2.0, r.get("f2"))):
            if rep is None:
                continue
            calc = fbeta(r["tp"], r["fp"], r["fn"], beta)
            d = abs(calc - rep)
            record("PASS" if d <= 6e-4 else "FAIL", f"{label} {key}: tính lại {name} từ tp/fp/fn",
                   f"tính {calc:.4f} / báo cáo {rep:.4f}")
    if "B0" in rows:
        expect = pos_val / n_val
        diff = abs(rows["B0"]["ap"] - expect)
        record("PASS" if diff < 1e-3 else "FAIL", f"{label} B0: AP Dummy = tỷ lệ dương Validation",
               f"AP {rows['B0']['ap']:.4f} (kỳ vọng {expect:.4f})")


def compare_ac(a, c, tol, la="A", lc="C"):
    for key in ("B0", "B1", "B2"):
        if key in a and key in c:
            d = abs(a[key]["ap"] - c[key]["ap"])
            status = "PASS" if d <= tol else ("WARN" if d <= 5 * tol else "FAIL")
            record(status, f"So {la} với {lc}, AP Validation {key}",
                   f"{la} {a[key]['ap']:.4f} / {lc} {c[key]['ap']:.4f} / lệch {d:.4f} (dung sai {tol})")
        else:
            record("INFO", f"So {la} với {lc}, AP Validation {key}", "thiếu ở một trong hai bên")


# --------------------------------------------------------------------------- Chọn ngưỡng độc lập
def fbeta(tp, fp, fn, beta):
    denom = (1 + beta ** 2) * tp + beta ** 2 * fn + fp
    return (1 + beta ** 2) * tp / denom if denom else 0.0


def fbeta_at(y, p, thr, beta):
    h = np.asarray(p) >= thr
    y = np.asarray(y).astype(bool)
    return fbeta(int((h & y).sum()), int((h & ~y).sum()), int((~h & y).sum()), beta)


def best_threshold(y, p, beta=2.0, tie="lowest", grid=None):
    """Ngưỡng tối ưu F-beta trên lưới; hòa (trong 1e-12) -> ngưỡng nhỏ nhất (lowest) hoặc lớn nhất (highest)."""
    grid = THR_GRID if grid is None else np.asarray(grid)
    scores = np.array([fbeta_at(y, p, t, beta) for t in grid])
    top = np.flatnonzero(scores >= scores.max() - 1e-12)
    i = int(top[0] if tie == "lowest" else top[-1])
    return float(grid[i]), float(scores[i]), int(len(top))


def check_threshold(key, yva, p, reported, args):
    """So ngưỡng QA tự chọn với ngưỡng A/C báo cáo cho mô hình `key`."""
    beta = float(args.beta)
    thr_qa, f_qa, n_tied = best_threshold(yva, p, beta, args.tie)
    name = f"F{args.beta:g}"
    record("INFO", f"Chọn ngưỡng độc lập {key} ({name}, hòa -> {args.tie})",
           f"QA ngưỡng {thr_qa:.4f}, {name} {f_qa:.4f}, số ngưỡng hòa {n_tied}")
    compared = False
    for label, rows in reported:
        if not rows or key not in rows or rows[key].get("thr") is None:
            continue
        compared = True
        thr_rep = float(rows[key]["thr"])
        on_grid = bool(np.min(np.abs(THR_GRID - thr_rep)) <= 1.5e-3)
        if not on_grid:
            record("WARN", f"{label} {key}: ngưỡng báo cáo nằm trên lưới 199 mức", f"{thr_rep:.4f} không thuộc linspace(0.01, 0.99, 199)")
        f_rep = fbeta_at(yva, p, thr_rep, beta)
        diff = abs(thr_qa - thr_rep)
        gap = f_qa - f_rep
        detail = (f"QA ngưỡng {thr_qa:.4f} ({name} {f_qa:.4f}) / {label} ngưỡng {thr_rep:.4f} "
                  f"({name} tại ngưỡng đó, trên xác suất của QA: {f_rep:.4f}) / lệch ngưỡng {diff:.4f}")
        if diff <= args.thr_tol:
            record("PASS", f"{label} {key}: ngưỡng tối ưu {name} trùng QA", detail)
        elif gap <= 0.002:
            record("WARN", f"{label} {key}: ngưỡng khác QA nhưng {name} gần bằng nhau (đỉnh phẳng hoặc quy tắc hòa)",
                   detail + f" / chênh {name} {gap:.4f}")
        else:
            record("FAIL", f"{label} {key}: ngưỡng báo cáo KHÔNG phải ngưỡng tối ưu {name} trên Validation", detail)
    if not compared and any(rows for _, rows in reported):
        record("INFO", f"Ngưỡng báo cáo {key}", "file A/C không có cột ngưỡng (threshold/thr) để so; bỏ qua so sánh ngưỡng")


# --------------------------------------------------------------------------- 5. Chạy lại độc lập
def rerun(args, X, y, splits, a, c, b=None):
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
    if args.rerun_xgb:
        try:
            from xgboost import XGBClassifier
            n_est, depth, lr = args.rerun_xgb.split(",")
            models["B3"] = XGBClassifier(n_estimators=int(n_est), max_depth=int(depth), learning_rate=float(lr),
                                         tree_method="hist", eval_metric="aucpr", random_state=SEED, n_jobs=-1)
        except ImportError:
            record("WARN", "Chạy lại B3 (XGBoost)", "Chưa cài xgboost trên máy QA: pip install xgboost")
    if args.rerun_lr:
        models["B1"] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED))
    if args.rerun_rf:
        n_est, depth = args.rerun_rf.split(",")
        models["B2"] = RandomForestClassifier(
            n_estimators=int(n_est), max_depth=(None if depth.lower() == "none" else int(depth)),
            n_jobs=-1, random_state=SEED)
    for key, model in models.items():
        model.fit(Xtr, ytr)
        proba = model.predict_proba(Xva)[:, 1]
        ap = float(average_precision_score(yva, proba))
        tol = args.tol if key == "B1" else 5 * args.tol  # RF/XGBoost phụ thuộc siêu tham số
        for label, rep in (("A", a), ("B", b), ("C", c)):
            if rep and key in rep:
                d = abs(ap - rep[key]["ap"])
                status = "PASS" if d <= tol else ("WARN" if d <= 5 * tol else "FAIL")
                record(status, f"Chạy lại {key} so với {label}",
                       f"QA {ap:.4f} / {label} {rep[key]['ap']:.4f} / lệch {d:.4f} (dung sai {tol})")
        if not any(rep and key in rep for rep in (a, b, c)):
            record("INFO", f"Chạy lại {key}", f"AP Validation {ap:.4f} (không có số báo cáo để so)")
        check_threshold(key, yva, proba, (("A", a), ("B", b), ("C", c)), args)


# --------------------------------------------------------------------------- 6. Số TEST của B
def check_b_test(args):
    """Tính lại ma trận nhầm lẫn và AP của B từ test_predictions.npz, so với final_test_metrics.csv.
    Ngưỡng trong CSV bị làm tròn 4 chữ số nên cho phép lệch vài dòng (WARN), lệch lớn là FAIL."""
    from sklearn.metrics import average_precision_score
    z = np.load(args.b_npz)
    y = z["y_test"].astype(int)
    df = pd.read_csv(args.b_final)
    record("INFO", "Test của B", f"{len(y):,} mẫu, {int(y.sum()):,} dương (file npz)")
    names = {"primary": "primary", "stacking": "stacking", "random_forest": "random_forest",
             "logistic": "logistic", "decision_tree": "decision_tree", "dummy": "dummy"}
    for _, r in df.iterrows():
        cfg = str(r["config"]) if "config" in df.columns else None
        m = cfg if (cfg and f"proba_{cfg}" in z.files) else names.get(str(r["model"]))
        if m is None or f"proba_{m}" not in z.files:
            continue
        p = z[f"proba_{m}"]
        h = (p >= float(r["threshold"])).astype(int)
        tp = int(((h == 1) & (y == 1)).sum()); fp = int(((h == 1) & (y == 0)).sum())
        fn = int(((h == 0) & (y == 1)).sum()); tn = int(((h == 0) & (y == 0)).sum())
        rep = (int(r["n_tp"]), int(r["n_fp"]), int(r["n_fn"]), int(r["n_tn"]))
        diff = max(abs(a - b) for a, b in zip((tp, fp, fn, tn), rep))
        status = "PASS" if diff == 0 else ("WARN" if diff <= 10 else "FAIL")
        record(status, f"B test {m} {r['threshold_rule']}: ma trận nhầm lẫn",
               f"tính {(tp, fp, fn, tn)} / báo cáo {rep}")
        if r["threshold_rule"] == df["threshold_rule"].iloc[0]:
            ap = float(average_precision_score(y, p))
            record("PASS" if abs(ap - float(r["AP"])) <= 6e-4 else "FAIL", f"B test {m}: AP",
                   f"tính {ap:.4f} / báo cáo {float(r['AP']):.4f}")


# --------------------------------------------------------------------------- 8. File xác suất + khóa của C
def check_c_artifacts(args, y_all=None, ref=None):
    """Kiểm val_predictions_C.npz / test_predictions_C_*.npz so với c_locked_config.json và CSV của C.
    Không chạy lại mô hình: tính lại từ chính xác suất C đã lưu. y_all, ref (split chuẩn) tùy chọn."""
    from sklearn.metrics import average_precision_score
    lock = json.loads(Path(args.c_lock).read_text(encoding="utf-8")) if args.c_lock else None
    results = pd.read_csv(args.c_results) if args.c_results else None
    beta = float(args.beta)
    name = f"F{args.beta:g}"

    def csv_row(model, split):
        if results is None or "model" not in results:
            return None
        sub = results[(results["model"] == model) & (results["split"].astype(str).str.lower() == split)
                      & results["threshold_rule"].astype(str).str.contains("val|max", case=False)]
        return None if sub.empty else sub.iloc[-1]

    def compare_row(label, model, split, y, p, thr):
        r = csv_row(model, split)
        h = (p >= thr)
        yb = y.astype(bool)
        got = (int((h & yb).sum()), int((h & ~yb).sum()), int((~h & yb).sum()), int((~h & ~yb).sum()))
        ap = float(average_precision_score(y, p))
        record("INFO", f"{label} {model} ({split}): tính lại từ xác suất C",
               f"AP {ap:.4f}, ngưỡng {thr:.4f}, (tp,fp,fn,tn) {got}")
        if r is None:
            return
        rep_cm = (int(r["n_tp"]), int(r["n_fp"]), int(r["n_fn"]), int(r["n_tn"]))
        diff = max(abs(x - z) for x, z in zip(got, rep_cm))
        record("PASS" if diff == 0 else ("WARN" if diff <= 10 else "FAIL"),
               f"{label} {model} ({split}): ma trận nhầm lẫn tại ngưỡng khóa", f"tính {got} / CSV {rep_cm}")
        col = "AP" if "AP" in r.index else "average_precision"
        record("PASS" if abs(ap - float(r[col])) <= 6e-4 else "FAIL", f"{label} {model} ({split}): AP",
               f"tính {ap:.4f} / CSV {float(r[col]):.4f}")

    if args.c_val_npz:
        z = np.load(args.c_val_npz, allow_pickle=False)
        yv = z["y_val"].astype(int)
        idx = z["idx_val"]
        record("INFO", "C val npz", f"{len(yv):,} mẫu, {int(yv.sum()):,} dương")
        if lock and "val_predictions_file_sha256" in lock:
            ok = sha256_file(args.c_val_npz) == lock["val_predictions_file_sha256"]
            record("PASS" if ok else "FAIL", "C: SHA file val_predictions khớp khóa")
        if y_all is not None:
            record("PASS" if np.array_equal(np.asarray(y_all)[idx], yv) else "FAIL",
                   "C val npz: nhãn khớp dữ liệu gốc theo idx_val")
        if ref is not None:
            record("PASS" if np.array_equal(np.sort(idx), ref["validation"]) else "FAIL",
                   "C val npz: idx_val trùng Validation chuẩn")
        for key in [k for k in z.files if k.startswith("proba_")]:
            model = key[len("proba_"):]
            p = z[key]
            if lock and model in lock["models"]:
                e = lock["models"][model]
                record("PASS" if array_sha(p) == e["val_scores_sha256"] else "FAIL",
                       f"C {model}: SHA xác suất Validation khớp khóa")
                thr_lock = float(e["threshold"])
                thr_qa, f_qa, n_tied = best_threshold(yv, p, beta, args.tie)
                if abs(thr_qa - thr_lock) <= args.thr_tol:
                    record("PASS", f"C {model}: ngưỡng khóa là ngưỡng tối ưu {name} (hòa -> {args.tie})",
                           f"QA {thr_qa:.4f} / khóa {thr_lock:.4f}")
                else:
                    gap = f_qa - fbeta_at(yv, p, thr_lock, beta)
                    record("WARN" if gap <= 0.002 else "FAIL",
                           f"C {model}: ngưỡng khóa KHÁC ngưỡng tối ưu {name} tính lại",
                           f"QA {thr_qa:.4f} ({name} {f_qa:.4f}) / khóa {thr_lock:.4f} / chênh {name} {gap:.4f}")
                compare_row("C", model, "val", yv, p, thr_lock)
            else:
                record("INFO", f"C {model}: không có trong khóa", "bỏ qua kiểm ngưỡng")

    if args.c_test_npz:
        t = np.load(args.c_test_npz, allow_pickle=False)
        yt = t["y_test"].astype(int)
        idx_t = t["idx_test"]
        record("INFO", "C test npz", f"{len(yt):,} mẫu, {int(yt.sum()):,} dương")
        if args.c_val_npz:
            ov = len(set(np.load(args.c_val_npz)["idx_val"].tolist()) & set(idx_t.tolist()))
            record("PASS" if ov == 0 else "FAIL", "C: Validation và Test không chồng lấn", f"{ov} chỉ số chung")
        if y_all is not None:
            record("PASS" if np.array_equal(np.asarray(y_all)[idx_t], yt) else "FAIL",
                   "C test npz: nhãn khớp dữ liệu gốc theo idx_test")
        if ref is not None:
            record("PASS" if np.array_equal(np.sort(idx_t), ref["test"]) else "FAIL",
                   "C test npz: idx_test trùng Test chuẩn")
        for key in [k for k in t.files if k.startswith("proba_")]:
            model = key[len("proba_"):]
            if lock and model in lock["models"]:
                compare_row("C", model, "test", yt, t[key], float(lock["models"][model]["threshold"]))


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="đường dẫn file CSV gốc (có thể bỏ khi chỉ kiểm file xác suất của C)")
    ap.add_argument("--split-npz", help="split_indices.npz của A (khóa train/validation/test)")
    ap.add_argument("--idx-dir", help="thư mục chứa idx_train.npy, idx_val.npy, idx_test.npy của B")
    ap.add_argument("--a-metrics", help="validation_metrics.csv của A")
    ap.add_argument("--c-metrics", help="results_C_baseline_none.csv của C")
    ap.add_argument("--tol", type=float, default=0.002, help="dung sai AP giữa hai bên (mặc định 0.002)")
    ap.add_argument("--rerun-lr", action="store_true", help="tự chạy lại Logistic Regression và so AP")
    ap.add_argument("--rerun-rf", metavar="N,DEPTH", help="tự chạy lại Random Forest, ví dụ 300,12 hoặc 300,none")
    ap.add_argument("--rerun-xgb", metavar="N,DEPTH,LR", help="tự chạy lại XGBoost không trọng số (B3), ví dụ 160,4,0.08 (cần xgboost)")
    ap.add_argument("--beta", type=float, default=2.0, help="F-beta để chọn ngưỡng (mặc định 2 = F2, protocol v1.0)")
    ap.add_argument("--tie", choices=["lowest", "highest"], default="lowest",
                    help="quy tắc khi hòa ngưỡng (mặc định lowest = ngưỡng nhỏ nhất)")
    ap.add_argument("--thr-tol", type=float, default=0.001, help="dung sai khi so ngưỡng QA với ngưỡng báo cáo")
    ap.add_argument("--ref-method", choices=["a", "b"], default="b",
                    help="cách chia chuẩn: b = B/C/B4 (mặc định, protocol v1.0), a = cách cũ của A")
    ap.add_argument("--b-val", help="val_metrics.csv của B (kết quả Validation)")
    ap.add_argument("--c-val-npz", help="val_predictions_C.npz của C (xác suất Validation)")
    ap.add_argument("--c-test-npz", help="test_predictions_C_*.npz của C")
    ap.add_argument("--c-lock", help="c_locked_config.json của C")
    ap.add_argument("--c-results", help="results_C_*.csv tương ứng với file npz (baseline hoặc Xie)")
    ap.add_argument("--b-npz", help="test_predictions.npz của B")
    ap.add_argument("--b-final", help="final_test_metrics.csv của B (dùng cùng --b-npz)")
    ap.add_argument("--expect-sha", help="SHA-256 ghi trong README")
    ap.add_argument("--expect-rows", type=int, default=253680)
    ap.add_argument("--expect-positives", type=int, default=35346)
    ap.add_argument("--expect-duplicates", type=int, default=24206)
    ap.add_argument("--report", default=None, help="file JSON báo cáo (mặc định docs/qa_baseline_report.json)")
    args = ap.parse_args()

    if args.data:
        loaded = check_data(args)
    else:
        loaded = None
        record("INFO", "Dữ liệu gốc", "Bỏ qua: không có --data (chỉ kiểm file được truyền)")
    splits, a_rows, c_rows, b_rows = None, None, None, None
    y_for_c, ref_for_c = None, None
    if loaded is not None:
        X, y = loaded
        sources = load_splits(args)
        checked = []
        for raw, source in sources:
            sp = check_splits(raw, source, y, X, args.ref_method)
            if sp is not None:
                checked.append((source, sp))
        if len(sources) == 2:
            a, b = sources[0][0], sources[1][0]
            same = all(k in a and k in b and np.array_equal(np.sort(a[k]), np.sort(b[k])) for k in SPLIT_NAMES)
            record("PASS" if same else "FAIL", "Chỉ số của A trùng chỉ số của B",
                   "" if same else "hai bộ chỉ số khác nhau: không so sánh số của A và B/C trực tiếp được")
        if not sources:
            record("INFO", "Kiểm tra chia tập", "Bỏ qua: không có --split-npz hoặc --idx-dir")
        splits = checked[-1][1] if checked else None
        y_for_c = np.asarray(y)
        ref_for_c = reference_splits(y_for_c, args.ref_method)
        if splits is not None:
            if args.a_metrics:
                a_rows, _ = load_reported(args.a_metrics, "A")
                check_reported(a_rows, "A", y, splits)
            if args.c_metrics:
                c_rows, c_has_test = load_reported(args.c_metrics, "C")
                check_reported(c_rows, "C", y, splits)
                if c_has_test:
                    record("WARN", "C đã chấm Test", "Kết quả C có hàng split=test: kiểm tra sổ chạy (Test chỉ được chấm một lần)")
            if args.b_val:
                b_rows, _ = load_reported(args.b_val, "B")
                check_reported(b_rows, "B", y, splits)
            if a_rows and c_rows:
                compare_ac(a_rows, c_rows, args.tol)
            if b_rows and c_rows:
                compare_ac(b_rows, c_rows, args.tol, "B", "C")
            if a_rows and b_rows:
                compare_ac(a_rows, b_rows, args.tol, "A", "B")
            if args.rerun_lr or args.rerun_rf or args.rerun_xgb:
                rerun(args, X, y, splits, a_rows, c_rows, b_rows)
        elif sources:
            record("INFO", "Bỏ qua so sánh kết quả", "vì chia tập không hợp lệ")
    if args.b_val and b_rows is None:  # không có dữ liệu/split: vẫn kiểm nội dung file B
        b_rows, _ = load_reported(args.b_val, "B")
        check_reported(b_rows, "B", None, None)
        if b_rows and c_rows:
            compare_ac(b_rows, c_rows, args.tol, "B", "C")
    if args.b_npz and args.b_final:
        check_b_test(args)
    if args.c_val_npz or args.c_test_npz:
        check_c_artifacts(args, y_for_c, ref_for_c)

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