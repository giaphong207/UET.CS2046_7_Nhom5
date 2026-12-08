"""Kiểm tra thư mục kết quả A4/A5 đủ file và đúng trạng thái.
  python reproducibility/check_run_dir.py --a4-dir DIR [--a5-dir DIR] [--official]
--official: yêu cầu chạy trên CSV Kaggle gốc + split chung + 1000 lần bootstrap; không chấp nhận SMOKE/SYNTHETIC."""
import argparse
import json
import sys
from pathlib import Path

CSV_SHA = "19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0"
ARCHIVE_SHA = "26f95eee418ae5510ce7e2f27369f02cf3385104dadb0b327715ef924c11bae3"
A4_FILES = ["manifest.json", "config.yaml", "dataset_sha256.txt", "dataset_audit.json", "versions.json",
            "split_indices.npz", "split_manifest.json", "cv_results.csv", "ablation.csv",
            "validation_metrics.csv", "validation_reference_metrics.csv", "feature_sets.json",
            "selection.json", "selection_lock.json", "threshold_search.json", "test_exposure_log.json",
            "test_metrics.csv", "test_reference_metrics.csv", "test_predictions.csv", "fitted_models.joblib"]
A5_FILES = ["manifest_a5.json", "paired_bootstrap_ap.csv", "paired_bootstrap_summary.json",
            "additional_metrics.csv", "subgroups_test.csv", "error_cases.csv",
            "precision_recall_test.png", "roc_test.png", "confusion_matrix_final.png", "calibration_final.png"]

ap = argparse.ArgumentParser()
ap.add_argument("--a4-dir", required=True)
ap.add_argument("--a5-dir")
ap.add_argument("--official", action="store_true")
a = ap.parse_args()
errs = []


def need(root, names):
    for n in names:
        p = Path(root) / n
        if not p.is_file() or p.stat().st_size == 0:
            errs.append(f"thiếu/rỗng: {root}/{n}")


need(a.a4_dir, A4_FILES)
m = json.loads((Path(a.a4_dir) / "manifest.json").read_text(encoding="utf-8")) if (Path(a.a4_dir) / "manifest.json").exists() else {}
print(f"[A4] status={m.get('status')} | split_mode={m.get('split_mode')} | rows={m.get('total_rows')}/{m.get('source_rows')}")
if a.a5_dir:
    need(a.a5_dir, A5_FILES)
    m5p = Path(a.a5_dir) / "manifest_a5.json"
    m5 = json.loads(m5p.read_text(encoding="utf-8")) if m5p.exists() else {}
    print(f"[A5] status={m5.get('status')} | A4 run={m5.get('source_a4_run_id')}")
    if m5.get("source_a4_run_id") != m.get("run_id"):
        errs.append("A5 không trỏ đúng run A4")
if a.official:
    st = str(m.get("status", ""))
    if any(t in st for t in ("SMOKE", "SYNTHETIC", "QA")):
        errs.append(f"status A4 = {st}: không phải kết quả nghiên cứu")
    if m.get("dataset_sha256") != CSV_SHA:
        errs.append("dataset_sha256 khác CSV Kaggle gốc")
    if m.get("source_rows") != 253680 or m.get("total_rows") != 253680:
        errs.append("không dùng đủ 253.680 dòng")
    if m.get("shared_split_archive_sha256") != ARCHIVE_SHA:
        errs.append("không dùng archive split chung đã verify")
    if a.a5_dir:
        s = json.loads((Path(a.a5_dir) / "paired_bootstrap_summary.json").read_text(encoding="utf-8"))
        txt = json.dumps(s)
        if "1000" not in txt:
            errs.append("không thấy 1000 lần bootstrap trong paired_bootstrap_summary.json")
for e in errs:
    print("[LỖI]", e)
if errs:
    sys.exit(1)
print("[OK] thư mục kết quả đầy đủ" + (" và đạt điều kiện OFFICIAL" if a.official else " (chế độ thường)"))
