"""So hai lần chạy A4 V4 DEV độc lập (cùng dữ liệu/protocol/môi trường): kết quả nghiên cứu phải GIỐNG HỆT, chỉ được khác
những thứ vốn không tất định: run_id/thời gian/đường dẫn, thời gian fit, và nhiễu dấu phẩy động rất nhỏ ở điểm dự đoán
(Random Forest, n_jobs=2). Mọi khác biệt khác -> thoát mã 1.
  python reproducibility/compare_dev_runs.py RUN_1 RUN_2 [--prob-tol 1e-12]"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("run1")
ap.add_argument("run2")
ap.add_argument("--prob-tol", type=float, default=1e-12)
a = ap.parse_args()
A, B = Path(a.run1), Path(a.run2)
IGN_KEYS = ("run_id", "created", "timestamp", "started", "finished", "seconds", "path", "dir", "elapsed")
IGN_FILES = {"execution.log", "fitted_models.joblib", "manifest.json", "artifact_inventory.json", "selection_lock.json"}
fails = 0


def rep(ok, msg):
    global fails
    print(f"[{'OK' if ok else 'LỖI'}] {msg}")
    fails += (not ok)


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if not any(t in k.lower() for t in IGN_KEYS)}
    return [strip(v) for v in o] if isinstance(o, list) else o


sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
na, nb = sorted(p.name for p in A.iterdir() if p.is_file()), sorted(p.name for p in B.iterdir() if p.is_file())
rep(na == nb, f"cùng tập file ({len(na)})" if na == nb else f"tập file khác: {sorted(set(na) ^ set(nb))}")
identical, tolerated = [], []
for n in sorted(set(na) & set(nb)):
    if n in IGN_FILES:
        continue
    pa, pb = A / n, B / n
    if sha(pa) == sha(pb):
        identical.append(n)
        continue
    if n.endswith(".json"):
        ok = strip(json.loads(pa.read_text(encoding="utf-8"))) == strip(json.loads(pb.read_text(encoding="utf-8")))
        rep(ok, f"{n}: nội dung giống (bỏ run_id/thời gian/đường dẫn)")
        tolerated.append(n)
    elif n.endswith(".csv"):
        da, db = pd.read_csv(pa), pd.read_csv(pb)
        keep = [c for c in da.columns if not any(t in c.lower() for t in ("seconds", "time"))]
        rep(list(da.columns) == list(db.columns) and da[keep].equals(db[keep]), f"{n}: giống (bỏ cột thời gian fit)")
        tolerated.append(n)
    elif n.endswith(".npz"):
        za, zb = np.load(pa), np.load(pb)
        worst, ok = 0.0, set(za.files) == set(zb.files)
        for k in za.files:
            if k in ("row_index", "y_true") or za[k].dtype.kind in "iu":
                ok &= np.array_equal(za[k], zb[k])
            else:
                d = float(np.max(np.abs(za[k] - zb[k]))) if za[k].size else 0.0
                worst = max(worst, d)
                ok &= d <= a.prob_tol
        rep(ok, f"{n}: mảng giống; sai lệch điểm lớn nhất {worst:.2e} (dung sai {a.prob_tol:g})")
        tolerated.append(n)
    else:
        rep(False, f"{n}: khác byte và không thuộc loại được phép khác")
print(f"[INFO] giống hệt từng byte: {len(identical)} file; khác có kiểm soát: {len(tolerated)} file; bỏ qua (log/mô hình/hash/lock): {sorted(IGN_FILES & set(na))}")
for n in ("validation_metrics.csv", "validation_reference_metrics.csv", "threshold_search.json", "feature_sets.json"):
    if n in na:
        rep(n in identical, f"{n} giống hệt từng byte")
sa = json.loads((A / "selection.json").read_text(encoding="utf-8"))
sb = json.loads((B / "selection.json").read_text(encoding="utf-8"))
rep(all(sa[k] == sb[k] for k in ("final_model", "reduced_model", "final_threshold", "thresholds", "validation_ap")), "FINAL, REDUCED, ngưỡng và AP validation giống hệt")
print("\nKẾT LUẬN:", "TÁI LẬP ĐẠT" if not fails else f"KHÔNG ĐẠT ({fails} mục)")
sys.exit(1 if fails else 0)
