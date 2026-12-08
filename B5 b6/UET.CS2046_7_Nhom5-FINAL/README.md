# UET Diabetes — Bản nộp FINAL (B5 v5.4)

**Trạng thái:** Protocol V4 là *đề xuất chờ nhóm duyệt*. Gói này chứa mã nguồn và công cụ kiểm chứng; **không chứa** kết quả held-out. Tập test đã bị tiếp xúc hai lần: gói B v9 (LightGBM) và lượt **exploratory 06/12/2026** của A (run `m5_20261206T151904191668Z_4165fb65493b`, phạm vi `EXPLORATORY_NOT_INDEPENDENTLY_APPROVED`, chưa duyệt độc lập; kết quả không nằm trong gói này); test không được dùng để chọn lại mô hình. File reviewer vẫn PENDING, FINAL release vẫn **PENDING**.

**Môi trường chính thức (A4 V4 DEV):** Kaggle, Python **3.13.18**, lock 48 gói `v4_support/requirements-lock.txt` (SHA-256 `6864913e…`).
Smoke test trên máy cục bộ dùng Python 3.11+ với `reproducibility/requirements-smoke.txt`.

**Định danh bản nộp:**
- Gói: `UET_CS2046_7_Nhom5-FINAL_B5_v5_4.zip`
- Commit: `<điền bằng: git log -1 --format=%H>` (gói này không có `.git`; B cần gửi kèm)
- Tag: `B5_v5.4`
- Log smoke: `reproducibility/logs/b5_smoke_v5_4_20261208.log` (PASS ngày 08/12/2026, Python 3.13.18)

Hướng dẫn chạy V4 và checklist: `reproducibility/RUN_GUIDE_V4.md`. Kết quả A4 DEV thật và kiểm chứng: `reproducibility/REAL_DEV_VERIFICATION_20261201.md`.

---

## Ghi chú lịch sử (V3)

V3 keeps original rows/labels, AP ranking, three-fold stratified training CV,
XGBoost B3, validation F2 with the smallest exact-tie threshold, SHAP defaults
500/100, separate exact-X sensitivity and three same-run paired AP comparisons.
The exact B v9 split archive has been verified against the original CSV.

**Status: software implementation tested; real TRAINING-ONLY GroupSplit AP analysis complete.** Primary fold-local SelectFromModel
is implemented with weighted B3-configured XGBoost gain ranking and exact top-k budgets.
Official evaluation authorization remains PENDING; official A4 stops at that release gate. Historical B v9
LightGBM results remain historical. Official A4/A5 and real SHAP/LIME successes
are not established.

Descriptive primary-training CV mean AP: Stratified **0.4362740784**, Grouped
**0.4358097385**, Group minus Stratified **−0.0004643398**. Grouped folds have
zero exact-X group overlap. These results do not select the primary model or
establish held-out performance. See the [remediation report](research/lead_modeling/a4_a5/docs/FINAL_P2_REMEDIATION_REPORT.md)
for the sealed experiment identity and current checks. Verified numeric labels
map three-class 0/1/2 to binary 0/0/1; original CSV labels remain unchanged.

From the repository root, using Python 3.11 or later:

```bash
python -m pip install -e '.[dev]'
python -m pip check
python -m compileall -q src
PYTHONPATH=src python -m pytest research/lead_modeling/a4_a5/tests -q
python shared_splits/verify_shared_split.py --csv research/lead_modeling/a4_a5/data/diabetes_binary_health_indicators_BRFSS2015.csv
```

Báo cáo tích hợp V3 (lịch sử): [integration report](research/lead_modeling/a4_a5/docs/V3_INTEGRATION_REPORT.md).

See [the V3 implementation guide](research/lead_modeling/a4_a5/README.md),
[methodology notes](research/lead_modeling/a4_a5/docs/METHODOLOGY_NOTES.md)
and [protocol amendments](research/lead_modeling/a4_a5/config/PROTOCOL_AMENDMENTS_V3.json)
for commands, scientific boundaries and approval status. Use an editable
installation from the full repository; run assets are deliberately kept outside
the Python package. No datasets, model weights or experiment outputs belong in a
commit.

Local clean copies and Kaggle require the full repository layout: root
`src/diabetes_research/`, component V3 config/amendment, scripts and notebooks,
`shared_splits/` (including the archive), and root packaging/dependency metadata.
For notebook discovery, set the working directory inside that full copy; the
first cell searches the current directory and its parents. Mount the original
CSV separately and adjust `DATA`. Component-only copies cannot resolve V3.
Kaggle runtime reproduction: đã xác nhận ngày 02/12/2026; smoke v5.4 xem `reproducibility/logs/b5_smoke_v5_4_20261208.log`.
