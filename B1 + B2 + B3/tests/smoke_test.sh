#!/usr/bin/env bash
# Smoke test toàn pipeline (B5/B6) trên dữ liệu GIẢ, trong thư mục tạm -> không đụng report/results thật.
# Chạy từ thư mục gốc repo:  bash tests/smoke_test.sh        (~3-4 phút)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-python}"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
cp -r "$ROOT/code" "$TMP/code"; cd "$TMP"
rm -f "$TMP/code/runlog.py"      # mô phỏng CHẠY 1 FILE (Kaggle/Colab notebook): runlog phải dùng bản nhúng sẵn
$PY "$ROOT/tests/make_synthetic.py" data 6000

step() { echo; echo ">>> $*"; }
step "Khối runlog nhúng phải đồng bộ với code/runlog.py"
$PY "$ROOT/tools/embed_runlog.py" --check
step "Unit test: thẳng hàng 3 lớp (== 2) + ablation fold-local"
$PY -m pytest "$ROOT/tests/test_pipeline_units.py" -q -p no:cacheprovider
step "B2/B3 dev (mô phỏng ô notebook: exec, không có __file__, không có runlog.py)"
B_PHASE=dev $PY -c "exec(compile(open('code/b2_b3_pipeline.py', encoding='utf-8').read(), '<cell>', 'exec'), {'__name__': '__main__'})" > log_b23_dev.txt 2>&1
step "Kiểm tra bằng chứng 3 lớp + ablation fold-local"
$PY - <<'PYC'
import json, pandas as pd
a = json.load(open("report/results/B2_B3/aux_3class_alignment.json"))
assert a["aligned"] is True, a
assert a["crosstab_3class_x_binary"]["3class=1"]["binary=1"] == 0, "tien DTD phai ve nhi phan 0"
assert pd.read_csv("report/results/B2_B3/aux_3class_results.csv").shape[0] == 2
ab = pd.read_csv("report/results/B2_B3/ablation_preprocessing.csv")
assert ab["scope"].str.startswith("fold-local").all()
print("OK: 3 lớp thẳng hàng theo S9; ablation ghi scope fold-local")
PYC
step "B4 dev";     B_PHASE=dev  $PY code/b4_feature_selection.py > log_b4_dev.txt   2>&1
step "Pha TEST của B phải bị khóa khi không có B_ALLOW_TEST"
if B_PHASE=test $PY code/b2_b3_pipeline.py > log_lock.txt 2>&1; then echo "FAIL: test B không bị khóa"; exit 1; fi
grep -q "bị khóa" log_lock.txt && echo "OK: pha TEST của B bị khóa"
step "B2/B3 test (B_FAST=1, không bootstrap)"
B_PHASE=test B_FAST=1 B_ALLOW_TEST=1 $PY code/b2_b3_pipeline.py > log_b23_test.txt 2>&1
step "B4 test (B_FAST=1)"
B_PHASE=test B_FAST=1 B_ALLOW_TEST=1 $PY code/b4_feature_selection.py > log_b4_test.txt 2>&1

step "Kiểm tra chặn chạy lại test"
if B_PHASE=test B_ALLOW_TEST=1 $PY code/b2_b3_pipeline.py > log_rerun.txt 2>&1; then
  echo "FAIL: test chạy lại được"; exit 1; fi
grep -q "TEST da duoc chay" log_rerun.txt && echo "OK: chặn chạy lại"

step "Kiểm tra file kết quả"
for f in locked_config.json val_metrics.csv final_test_metrics.csv test_phase_done.json run_log_dev.txt run_log_test.txt; do
  test -s "report/results/B2_B3/$f" || { echo "THIẾU B2_B3/$f"; exit 1; }; done
for f in b4_locked_config.json b4_val_metrics.csv b4_final_test_metrics.csv b4_test_phase_done.json run_log_dev.txt; do
  test -s "report/results/B4/$f" || { echo "THIẾU B4/$f"; exit 1; }; done
step "Vẽ hình (mô phỏng MPLBACKEND của Kaggle: module://matplotlib_inline..., không có trong venv)"
MPLBACKEND=module://matplotlib_inline.backend_inline $PY code/make_report_figures.py > log_fig.txt 2>&1
echo; echo "SMOKE TEST: PASS"
