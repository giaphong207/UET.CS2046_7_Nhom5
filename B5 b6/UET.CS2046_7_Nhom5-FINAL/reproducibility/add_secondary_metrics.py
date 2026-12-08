"""Bổ sung F1-macro và MCC (cấu hình chung yêu cầu, gói A không xuất) từ ma trận nhầm lẫn tn/fp/fn/tp của A4.
Tính hậu kỳ, tất định, KHÔNG huấn luyện lại và KHÔNG chạm test lần nữa: chỉ đọc file metric đã có.
Đồng thời kiểm tra chéo f1/f2/precision/recall/specificity của A4 với giá trị tính lại từ ma trận nhầm lẫn.
  python reproducibility/add_secondary_metrics.py --a4-dir DIR --out-dir DIR_MOI
"""
import argparse
import math
import sys
from pathlib import Path

import pandas as pd

FILES = ["validation_metrics.csv", "validation_reference_metrics.csv", "test_metrics.csv", "test_reference_metrics.csv"]


def _div(a, b):
    return a / b if b else 0.0


def from_confusion(tn, fp, fn, tp, beta=2.0):
    prec, rec, spec = _div(tp, tp + fp), _div(tp, tp + fn), _div(tn, tn + fp)
    f1_pos = _div(2 * tp, 2 * tp + fp + fn)
    f1_neg = _div(2 * tn, 2 * tn + fn + fp)
    b2 = beta * beta
    f2 = _div((1 + b2) * prec * rec, b2 * prec + rec)
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / den if den else 0.0
    return {"precision": prec, "recall": rec, "specificity": spec, "f1": f1_pos,
            "f1_macro": (f1_pos + f1_neg) / 2, "f2": f2, "mcc": mcc}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--a4-dir", required=True)
    ap.add_argument("--out-dir", required=True, help="thư mục MỚI; không ghi vào thư mục A4 (A4 có kiểm tra toàn vẹn)")
    ap.add_argument("--tol", type=float, default=1e-9)
    a = ap.parse_args(argv)
    src, out = Path(a.a4_dir), Path(a.out_dir)
    if out.resolve() == src.resolve():
        sys.exit("--out-dir phải khác thư mục A4")
    out.mkdir(parents=True, exist_ok=True)
    worst = 0.0
    for name in FILES:
        p = src / name
        if not p.is_file():
            sys.exit(f"thiếu {p}")
        d = pd.read_csv(p)
        rows = []
        for _, r in d.iterrows():
            c = from_confusion(int(r.tn), int(r.fp), int(r.fn), int(r.tp))
            for k in ("precision", "recall", "specificity", "f1", "f2"):
                worst = max(worst, abs(c[k] - float(r[k])))
            rows.append({"source_file": name, "model": r.model, "split": r.split, "threshold": r.threshold,
                         "average_precision": r.average_precision, "roc_auc": r.roc_auc,
                         "f1": c["f1"], "f1_macro": c["f1_macro"], "f2": c["f2"], "mcc": c["mcc"],
                         "recall": c["recall"], "precision": c["precision"], "specificity": c["specificity"]})
        pd.DataFrame(rows).to_csv(out / f"secondary_{name}", index=False)
        print(f"[OK] {name}: {len(rows)} dòng -> {out / ('secondary_' + name)}")
    print(f"Sai lệch lớn nhất giữa chỉ số A4 và tính lại từ ma trận nhầm lẫn: {worst:.2e}")
    if worst > a.tol:
        sys.exit(f"[LỖI] chỉ số của A4 không khớp ma trận nhầm lẫn (> {a.tol})")


if __name__ == "__main__":
    main()
