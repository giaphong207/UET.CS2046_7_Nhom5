"""Kiểm tra kết quả A4/A5 (và B) có đúng 'Cấu hình thực nghiệm chung' (shared_config.yaml) không.
  python reproducibility/check_shared_config.py --a4-dir A4 [--a5-dir A5] [--b-dir research/b_pipeline/report/results/B2_B3] \\
         [--secondary-dir DIR] [--official]
--official: kiểm cả phần chỉ có ý nghĩa với chạy thật (253.680 dòng, CV 3 fold, bootstrap 1.000, số mẫu từng tập).
Không --official (smoke/QA): các mục đó chỉ ghi INFO."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

CFG = yaml.safe_load((Path(__file__).with_name("shared_config.yaml")).read_text(encoding="utf-8"))
ap = argparse.ArgumentParser()
ap.add_argument("--a4-dir")
ap.add_argument("--dev-dir", help="thư mục kết quả A4 V4 DEV (thay cho --a4-dir)")
ap.add_argument("--a5-dir")
ap.add_argument("--b-dir")
ap.add_argument("--secondary-dir")
ap.add_argument("--official", action="store_true")
a = ap.parse_args()
fails = 0


def chk(name, ok, detail="", official_only=False):
    global fails
    if official_only and not a.official:
        print(f"[INFO] {name}: {detail} (chỉ bắt buộc ở --official)")
        return
    print(f"[{'OK' if ok else 'LỖI'}] {name}" + (f": {detail}" if detail else ""))
    fails += (not ok)


if a.dev_dir:
    # ---- A4 V4 DEV: cấu hình nằm trong runtime_config.json; chỉ số phụ đã xuất trực tiếp ----
    D = Path(a.dev_dir)
    rc = json.loads((D / "runtime_config.json").read_text(encoding="utf-8"))
    mn = json.loads((D / "manifest.json").read_text(encoding="utf-8"))
    au = json.loads((D / "dataset_audit.json").read_text(encoding="utf-8"))
    vm = pd.read_csv(D / "validation_metrics.csv")
    F = np.load(D / "cv_fold_indices.npz")
    n_tr = sum(len(F[f"fold_{i}_validation"]) for i in range(3))
    n_va = len(np.load(D / "validation_predictions.npz")["row_index"])
    chk("Dataset: số dòng", au.get("rows") == CFG["dataset"]["rows"], str(au.get("rows")), True)
    nfeat = au.get("features") if isinstance(au.get("features"), int) else len(au.get("features", []))
    chk("Số đặc trưng", nfeat == CFG["dataset"]["features"], str(nfeat))
    chk("Số mẫu train/validation", (n_tr, n_va) == (CFG["split"]["counts"]["train"], CFG["split"]["counts"]["validation"]), f"{n_tr}/{n_va}", True)
    chk("Tỷ lệ train:validation ~ 70:15", abs(n_tr / (n_tr + 2 * n_va) - 0.70) < 0.01, f"train={n_tr}, val={n_va}")
    chk("Random seed", rc.get("seed") == CFG["seed"], str(rc.get("seed")))
    chk("Cross-validation 3 fold", rc.get("cv_folds") == CFG["cross_validation"]["folds"], str(rc.get("cv_folds")))
    tm = rc.get("threshold_metrics", {})
    chk("Ngưỡng: tối ưu F2 trên validation (lưới 199, score >= ngưỡng)",
        "F2" in tm.get("objective", "") and "validation only" in tm.get("objective", "") and "199" in tm.get("grid", "") and tm.get("label") == "probability >= threshold",
        tm.get("objective", ""))
    need = {"average_precision", "roc_auc", "f1", "f1_macro", "f2", "mcc", "recall", "precision", "specificity"}
    chk("Primary + secondary metrics có trực tiếp (AP, ROC-AUC, F1, F1-macro, F2, MCC, Recall, Precision, Specificity)", need <= set(vm.columns))
    bs = rc.get("bootstrap", {})
    chk("Bootstrap khai báo: 1.000 lần, 5 cặp, chỉ chạy trên held-out sau này",
        bs.get("attempts") == CFG["bootstrap"]["n"] and len(bs.get("comparisons", [])) == 5 and "prohibited" in bs.get("execution", ""),
        f"{bs.get('attempts')} lần, {len(bs.get('comparisons', []))} cặp")
    chk("Test không dùng để chọn mô hình/ngưỡng/đặc trưng (cờ manifest)",
        mn.get("held_out_prediction_performed") is False and mn.get("held_out_evaluation_performed") is False
        and mn.get("test_derived_selection_performed") is False)
    chk("Weighting: scale_pos_weight N0/N1 theo từng lần fit", rc.get("weighting") == "per_fit_scale_pos_weight_N0_over_N1")
    print("\nKẾT LUẬN:", "ĐẠT" if not fails else f"KHÔNG ĐẠT ({fails} mục)")
    sys.exit(1 if fails else 0)
if not a.a4_dir:
    ap.error("cần --a4-dir (V3) hoặc --dev-dir (V4)")
m = json.loads((Path(a.a4_dir) / "manifest.json").read_text(encoding="utf-8"))
tp = m.get("threshold_policy", {})
chk("Dataset: số dòng", m.get("source_rows") == CFG["dataset"]["rows"] and m.get("total_rows") == CFG["dataset"]["rows"],
    f"{m.get('source_rows')}/{m.get('total_rows')}", True)
chk("Số đặc trưng", len(m.get("features", [])) == CFG["dataset"]["features"], str(len(m.get("features", []))))
chk("Tỷ lệ train/val/test", [round(x, 2) for x in m.get("split_ratios", [])] == CFG["split"]["train_val_test"], str(m.get("split_ratios")))
sc = m.get("split_counts", {})
chk("Số mẫu từng tập", all(sc.get(k) == v for k, v in CFG["split"]["counts"].items()), str(sc), True)
chk("Random seed", m.get("seed") == CFG["seed"], str(m.get("seed")))
chk("Cross-validation Stratified 3-fold", m.get("cv_folds") == CFG["cross_validation"]["folds"], f"cv_folds={m.get('cv_folds')}", True)
chk("Ngưỡng: tối ưu F2 trên validation",
    tp.get("selection") == "maximize_f2_validation" and tp.get("beta") == CFG["threshold"]["beta"],
    f"{tp.get('selection')}, beta={tp.get('beta')}")
chk("Chọn k/ngưỡng chỉ trên validation", m.get("threshold_and_feature_k_selected_on") == "validation only")
chk("Test chỉ dùng sau khi khóa lựa chọn", m.get("test_used_after_selection_locked") is True)
v = pd.read_csv(Path(a.a4_dir) / "validation_metrics.csv")
chk("Primary metric (AP) có mặt", "average_precision" in v.columns)
need_direct = {"roc_auc", "f1", "f2", "recall", "precision", "specificity"}
chk("Secondary metrics trực tiếp (ROC-AUC, F1, F2, Recall, Precision, Specificity)", need_direct <= set(v.columns))
if a.secondary_dir:
    s = pd.read_csv(Path(a.secondary_dir) / "secondary_validation_metrics.csv")
    chk("F1-macro và MCC (bổ sung từ ma trận nhầm lẫn)", {"f1_macro", "mcc"} <= set(s.columns))
else:
    chk("F1-macro và MCC", {"tn", "fp", "fn", "tp"} <= set(v.columns),
        "A4 không xuất trực tiếp; chạy add_secondary_metrics.py (có thể tính chính xác từ tn/fp/fn/tp)")
if a.a5_dir:
    s5 = json.loads((Path(a.a5_dir) / "paired_bootstrap_summary.json").read_text(encoding="utf-8"))
    comps = s5.get("comparisons", {})
    n_ok = all(c.get("n_attempted_bootstrap") == CFG["bootstrap"]["n"] and c.get("paired_same_indices") is True
               and c.get("confidence_level") == CFG["bootstrap"]["confidence_level"] for c in comps.values())
    chk("Paired bootstrap 1.000 lần, CI 95%", bool(comps) and n_ok, f"{len(comps)} phép so sánh", True)
    chk("Bootstrap có paired + cùng chỉ số mẫu", bool(comps) and all(c.get("paired_same_indices") is True for c in comps.values()))
if a.b_dir:
    b = pd.read_csv(Path(a.b_dir) / "val_metrics.csv")
    want = {"AP", "auc_roc", "f1_class1", "f1_macro", "f2_class1", "mcc", "recall_1", "precision_1", "specificity"}
    chk("B: đủ chỉ số theo cấu hình", want <= set(b.columns))
    chk("B: seed và số fold", set(b.seed.unique()) == {42} and set(b.n_folds.unique()) == {3}, f"seed={set(b.seed)}, folds={set(b.n_folds)}")
    chk("B: có ngưỡng tối ưu F2", "thr_val_maxF2" in set(b.threshold_rule))
print("\nKẾT LUẬN:", "ĐẠT" if not fails else f"KHÔNG ĐẠT ({fails} mục)")
sys.exit(1 if fails else 0)
