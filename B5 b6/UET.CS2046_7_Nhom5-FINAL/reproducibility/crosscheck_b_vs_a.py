"""Đối chiếu AP validation: pipeline B (dev) vs A4. Là tiêu chí nghiệm thu B6.
  python reproducibility/crosscheck_b_vs_a.py --b-dir research/b_pipeline/report/results/B2_B3 --a4-dir <A4 run> [--tol 0.01]
Cùng split + cùng dữ liệu nên B0 phải GIỐNG HỆT; B1–B3/A1 khác nhau chỉ do cách tune (thang sai số --tol)."""
import argparse
import sys
from pathlib import Path

import pandas as pd

MAP = {"B0": "B0_dummy", "B1": "B1_logistic", "B2": "B2_random_forest", "B3": "B3_xgboost", "A1": "A1_xgboost"}
ap = argparse.ArgumentParser()
ap.add_argument("--b-dir", required=True)
ap.add_argument("--a4-dir", required=True)
ap.add_argument("--tol", type=float, default=0.01)
a = ap.parse_args()
b = pd.read_csv(Path(a.b_dir) / "val_metrics.csv")
b = b[b.threshold_rule == "thr_0.5"].set_index("config")
av = pd.read_csv(Path(a.a4_dir) / "validation_metrics.csv").set_index("model")
bad = 0
print(f"{'mô hình':8s} {'AP (A4)':>9s} {'AP (B)':>9s} {'Δ':>8s}  kết quả")
for k, cfg in MAP.items():
    if k not in av.index or cfg not in b.index:
        print(f"{k:8s} (thiếu ở một bên)")
        bad += 1
        continue
    ap_a, ap_b = float(av.loc[k, "average_precision"]), float(b.loc[cfg, "AP"])
    d = ap_b - ap_a
    tol = 1e-3 if k == "B0" else a.tol
    ok = abs(d) <= tol
    bad += (not ok)
    print(f"{k:8s} {ap_a:9.4f} {ap_b:9.4f} {d:+8.4f}  {'OK' if ok else 'LỆCH > ' + str(tol)}")
if bad:
    sys.exit(f"ĐỐI CHIẾU KHÔNG ĐẠT ({bad} dòng). Kiểm tra: cùng CSV? cùng split? cùng phiên bản thư viện? B đã chạy lại dev bản mới?")
print("ĐỐI CHIẾU ĐẠT")
