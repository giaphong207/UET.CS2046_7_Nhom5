#!/usr/bin/env bash
# B5/B6 - Smoke test toàn bộ repo FINAL (gói A + pipeline B tham chiếu) trên DỮ LIỆU GIẢ, trong thư mục tạm.
# Chạy từ bất kỳ đâu:  bash reproducibility/smoke_test.sh        (~5 phút)
# Không cần CSV thật, không ghi vào results/ thật, không đụng cổng official.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
PY="${PYTHON:-python}"
A=research/lead_modeling/a4_a5
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
export PYTHONPATH="src:$A/tests"
# Kaggle/Jupyter đặt MPLBACKEND=module://matplotlib_inline.backend_inline; venv không có matplotlib_inline nên import matplotlib sẽ ném ValueError.
export MPLBACKEND=Agg
step() { echo; echo ">>> $*"; }

step "1/10 Môi trường khớp requirements-smoke.txt + không mâu thuẫn lock A4 V4"
$PY reproducibility/verify_environment.py
$PY reproducibility/verify_lock_consistency.py
step "2/10 Biên dịch";                               $PY -m compileall -q src research/b_pipeline/code reproducibility
step "3/10 Pytest gói A (V3 + V4 = 311 test)";             $PY -m pytest $A/tests -q -p no:cacheprovider
step "4/10 Archive split chung (offline)";            $PY reproducibility/verify_archive_offline.py

step "5/10 A4 V4: authorization subject của repo == subject đã duyệt (nguồn bị ràng buộc không bị B5 sửa)"
$PY $A/scripts/run_a4_dev.py --subject > "$TMP/subject.json"
$PY - <<PYS
import json, sys
a = json.load(open("$TMP/subject.json")); b = json.load(open("reproducibility/expected_authorization_subject.json"))
sys.exit(0 if a == b else "subject phát ra từ repo KHÁC expected_authorization_subject.json")
PYS
echo "OK: subject khớp"

step "6/10 A4 V4: cổng cấp phép — thiếu approval phải dừng, template placeholder phải bị từ chối"
if $PY $A/scripts/run_a4_dev.py --data "$TMP/x.csv" --output "$TMP/dev_gate" > "$TMP/gate4.log" 2>&1; then
  echo "FAIL: DEV chạy được không có authorization"; exit 1; fi
test ! -e "$TMP/dev_gate" && echo "OK: không tạo thư mục kết quả khi thiếu approval"
if $PY reproducibility/check_approval.py --approval reproducibility/templates/A4_DEV_APPROVAL.template.json > /dev/null 2>&1; then
  echo "FAIL: check_approval chấp nhận template chưa điền"; exit 1; fi
echo "OK: template chưa điền bị từ chối"

step "7/10 A4 V4 DEV tổng hợp đủ 32 cấu hình -> kiểm tra độc lập + 24 kiểm thử âm/so sánh"
$PY reproducibility/make_synthetic_dev_run.py "$TMP/dev_syn/dev" 3000 > "$TMP/dev_syn.log" 2>&1
S="$TMP/dev_syn"
$PY reproducibility/check_dev_run.py --dev-dir "$S/dev" --split "$S/dev_split_for_check.npz" --labels "$S/dev_labels_for_check.csv"
$PY reproducibility/check_shared_config.py --dev-dir "$S/dev"
if $PY reproducibility/check_dev_run.py --dev-dir "$S/dev" --official > /dev/null 2>&1; then echo "FAIL: --official chấp nhận DEV giả"; exit 1; fi
echo "OK: check_dev_run --official từ chối DEV giả"
B5_DEV_DIR="$S/dev" B5_DEV_SPLIT="$S/dev_split_for_check.npz" B5_DEV_LABELS="$S/dev_labels_for_check.csv" \
  $PY -m pytest reproducibility/test_b5_tools.py -q -p no:cacheprovider

step "8/10 A4 V3 -> A5 trên dữ liệu giả (QA, giữ để hồi quy)"
$PY - <<PYQA
from test_protocol import toy_data
toy_data(n=400).to_csv("$TMP/synthetic.csv", index=False)
PYQA
$PY $A/scripts/run_a4.py --data "$TMP/synthetic.csv" --output-dir "$TMP/a4" --quick --demo       > "$TMP/a4.log" 2>&1
$PY $A/scripts/run_a5.py --data "$TMP/synthetic.csv" --a4-dir "$TMP/a4" --output-dir "$TMP/a5" --allow-smoke --bootstraps 1000 > "$TMP/a5.log" 2>&1
$PY reproducibility/check_run_dir.py --a4-dir "$TMP/a4" --a5-dir "$TMP/a5"

step "8b/10 Cấu hình thực nghiệm chung (F1-macro/MCC bổ sung, kiểm tra tuân thủ)"
$PY -m pytest reproducibility/test_shared_config_tools.py -q -p no:cacheprovider
$PY reproducibility/add_secondary_metrics.py --a4-dir "$TMP/a4" --out-dir "$TMP/sec"
$PY reproducibility/check_shared_config.py --a4-dir "$TMP/a4" --a5-dir "$TMP/a5" --secondary-dir "$TMP/sec"
if $PY reproducibility/check_shared_config.py --a4-dir "$TMP/a4" --a5-dir "$TMP/a5" --secondary-dir "$TMP/sec" --official > "$TMP/cfg_off.log" 2>&1; then
  echo "FAIL: --official chấp nhận chạy giả"; exit 1; fi
echo "OK: check_shared_config --official từ chối chạy giả"

step "9a/10 --official phải TỪ CHỐI kết quả giả"
if $PY reproducibility/check_run_dir.py --a4-dir "$TMP/a4" --a5-dir "$TMP/a5" --official > "$TMP/off.log" 2>&1; then
  echo "FAIL: --official chấp nhận kết quả giả"; exit 1; fi
echo "OK: kết quả giả bị từ chối ở chế độ official"

step "9b/10 Cổng release: A4 trên CSV không chuẩn, không --demo/--quick phải dừng"
if $PY $A/scripts/run_a4.py --data "$TMP/synthetic.csv" --output-dir "$TMP/a4_bad" > "$TMP/gate.log" 2>&1; then
  echo "FAIL: A4 official chạy được trên dữ liệu giả"; exit 1; fi
echo "OK: A4 official bị chặn"

step "10/10 Pipeline B (tham chiếu) + đối chiếu"
bash research/b_pipeline/tests/smoke_test.sh
$PY - <<PYX
import pandas as pd
pd.DataFrame({"config":["B0_dummy","B1_logistic","B2_random_forest","B3_xgboost","A1_xgboost"]*2,
  "threshold_rule":["thr_0.5"]*5+["thr_val_maxF2"]*5,"AP":[.1393,.4040,.4231,.4258,.4256]*2}).to_csv("$TMP/b_val.csv",index=False)
pd.DataFrame({"model":["B0","B1","B2","B3","A1"],"average_precision":[.1393,.4042,.4230,.4250,.4260]}).to_csv("$TMP/a_val.csv",index=False)
PYX
mkdir -p "$TMP/bdir" "$TMP/adir"; cp "$TMP/b_val.csv" "$TMP/bdir/val_metrics.csv"; cp "$TMP/a_val.csv" "$TMP/adir/validation_metrics.csv"
$PY reproducibility/crosscheck_b_vs_a.py --b-dir "$TMP/bdir" --a4-dir "$TMP/adir"
$PY -c "import pandas as pd; d=pd.read_csv('$TMP/adir/validation_metrics.csv'); d.loc[d.model=='B3','average_precision']=0.30; d.to_csv('$TMP/adir/validation_metrics.csv',index=False)"
if $PY reproducibility/crosscheck_b_vs_a.py --b-dir "$TMP/bdir" --a4-dir "$TMP/adir" > /dev/null 2>&1; then
  echo "FAIL: crosscheck không bắt được lệch"; exit 1; fi
echo "OK: crosscheck bắt được lệch"
echo; echo "REPO SMOKE TEST: PASS"
