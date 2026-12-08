> **Bản hiện hành cho A4 V4 DEV: xem `RUN_GUIDE_V4.md`.** Tài liệu này giữ cho quy trình V3 (`run_a4.py` → `run_a5.py`) và pipeline B.

# Hướng dẫn chạy và tái lập (B5) — bản FINAL theo gói A

**Quyết định của nhóm:** bản FINAL là gói A (`src/diabetes_research`, chạy `run_a4.py` → `run_a5.py`).
Test chỉ được đánh giá **một lần**, trong A4. Pipeline B (`research/b_pipeline`) chỉ chạy pha **DEV** để đối chiếu validation;
pha TEST của B bị khóa (chỉ mở bằng `B_ALLOW_TEST=1` cho smoke test dữ liệu giả). Code baseline của C không được chạy `--final`.

## 1. Môi trường (bắt buộc ghim phiên bản)

```bash
python -m venv .venv && source .venv/bin/activate          # Python >= 3.11
python -m pip install -r reproducibility/requirements-smoke.txt
python -m pip install --no-deps -e .
python reproducibility/verify_environment.py                 # phải in "MÔI TRƯỜNG KHỚP"
```

Lý do ghim: với bản mới nhất của thư viện (xgboost 3.4.1, numpy 2.5.5) **27/295 test của gói A fail**
(`sensitivity.native.enable_categorical`). Với bộ trong `reproducibility/requirements-smoke.txt`: **295/295 pass** (đã chạy trên Python 3.12/Linux; A validate trên 3.11/macOS).
SHAP/LIME (`requirements-explain.txt`) chưa được ghim hay kiểm chứng; cài riêng khi cần, rồi ghi phiên bản vào báo cáo.

## 2. Dữ liệu và split chung

- CSV Kaggle gốc `diabetes_binary_health_indicators_BRFSS2015.csv`, SHA-256 `19f367e3…b1d0` (253.680 dòng), đặt vào `research/lead_modeling/a4_a5/data/` (không commit).
- Split chung `shared_splits/shared_split_indices.npz` (SHA-256 `26f95eee…bae3`): 177.576 / 38.052 / 38.052, đúng công thức B v9. Không tạo lại, không sắp xếp lại.

```bash
python reproducibility/verify_archive_offline.py                                   # không cần CSV
python shared_splits/verify_shared_split.py --csv research/lead_modeling/a4_a5/data/diabetes_binary_health_indicators_BRFSS2015.csv
```

## 3. Kiểm tra trước khi chạy thật (~5 phút, dữ liệu giả)

```bash
bash reproducibility/smoke_test.sh        # phải kết thúc bằng "REPO SMOKE TEST: PASS"
```

Gồm 8 bước: môi trường, biên dịch, 295 pytest, archive split, A4→A5 giả, từ chối kết quả giả ở `--official`, cổng release chặn A4 trên CSV không chuẩn, pipeline B + đối chiếu B–A.
Đây là bước B6 ("chạy lại từ đầu"): làm trên máy sạch/Kaggle mới, không dùng lại thư mục kết quả cũ.

## 4. Chạy FINAL (A4 → A5)

**Cổng release:** A4 chạy thật chỉ được khi `research/lead_modeling/a4_a5/config/PROTOCOL_AMENDMENTS_V3.json` →
`decisions.official_run_release.status == "APPROVED"`. Hiện là **PENDING**. Chỉ lead A sửa sau khi cả nhóm duyệt; B5 không tự sửa.
Trước đó phải xong: mục 3 PASS; B/C/A chạy lại dev trên cùng bản đóng băng; mục 5 (đối chiếu) đạt.

```bash
D=research/lead_modeling/a4_a5/data/diabetes_binary_health_indicators_BRFSS2015.csv
R=research/lead_modeling/a4_a5/results
python research/lead_modeling/a4_a5/scripts/run_a4.py --data $D --output-dir $R/a4_final_001 --trials 10 --cv 3 \
   --shared-split-indices shared_splits/shared_split_indices.npz --shared-split-manifest shared_splits/shared_split_manifest.json
python research/lead_modeling/a4_a5/scripts/run_a5.py --data $D --a4-dir $R/a4_final_001 --output-dir $R/a5_final_001 --bootstraps 1000
python reproducibility/check_run_dir.py --a4-dir $R/a4_final_001 --a5-dir $R/a5_final_001 --official
python reproducibility/add_secondary_metrics.py --a4-dir $R/a4_final_001 --out-dir $R/secondary_final_001   # F1-macro, MCC
python reproducibility/check_shared_config.py --a4-dir $R/a4_final_001 --a5-dir $R/a5_final_001 --secondary-dir $R/secondary_final_001 --official
```

**Cấu hình thực nghiệm chung** (`reproducibility/shared_config.yaml`): 253.680 dòng, 21 đặc trưng, 70/15/15, seed 42, Stratified 3-fold,
AP là chỉ số chính; ROC-AUC, F1, F1-macro, F2, MCC, Recall, Precision, Specificity là chỉ số phụ; ngưỡng tối ưu F2 trên validation; bootstrap ghép cặp 1.000 lần.
`check_shared_config.py` kiểm từng dòng. Gói A không xuất trực tiếp **F1-macro và MCC**; `add_secondary_metrics.py` tính chính xác từ ma trận nhầm lẫn (tn/fp/fn/tp)
của A4 (không huấn luyện lại, không đụng test lần nữa, ghi ra thư mục riêng) và kiểm chéo F1/F2/precision/recall/specificity của A4 (sai lệch ~1e-16).
Với B: thêm `--b-dir research/b_pipeline/report/results/B2_B3`.

Mỗi lần chạy dùng **thư mục output mới** (không ghi đè). Thêm `--shap --lime --shap-samples 500 --shap-background-samples 100` cho A5 khi đã cài explain.
Kaggle: dùng cùng lệnh, `cd` vào bản sao đầy đủ của repo, `--data` trỏ tới file trong `/kaggle/input/...`, output vào `/kaggle/working/`.
Phải chạy **cả repo** (không chỉ thư mục `a4_a5`).

## 5. Đối chiếu pipeline B với A (tiêu chí nghiệm thu B6)

Pipeline B tìm CSV và ghi kết quả **theo thư mục hiện tại**, nên phải chạy từ `research/b_pipeline` (không chạy từ gốc repo, kẻo kết quả rơi sai chỗ):

```bash
cd research/b_pipeline
mkdir -p data && ln -sf "$(cd ../lead_modeling/a4_a5/data && pwd)/diabetes_binary_health_indicators_BRFSS2015.csv" data/   # hoặc cp
export B_PHASE=dev B_CANONICAL=1 B_SHARED_NPZ=../../shared_splits/shared_split_indices.npz
python code/b2_b3_pipeline.py          # ~30 phút; ghi report/results/B2_B3/ + run_log_dev.txt
python code/b4_feature_selection.py
cd ../..
python reproducibility/crosscheck_b_vs_a.py --b-dir research/b_pipeline/report/results/B2_B3 --a4-dir $R/a4_final_001
```

Kết quả DEV cũ của B (mã 22/11, lock định dạng cũ) đã được chuyển vào `report/results/_archive_code_2026-11-22/`; chạy dev sẽ ghi kết quả mới vào `report/results/B2_B3` và `B4`.
Từ mã 2026-11-25.2: nghiệm phụ 3 lớp dùng điều kiện `Diabetes_012 == 2` (S9) và ablation dedup/majority là fold-local; bằng chứng ở `aux_3class_alignment.json`, `ablation_preprocessing.csv`.
`B_CANONICAL=1` dừng nếu CSV/split khác bản chuẩn. B0 phải khớp gần tuyệt đối; B1–B3, A1 lệch ≤ 0,01 AP (khác nhau chỉ do cách tune).
Lệch hơn → kiểm tra CSV, split, phiên bản thư viện, và B đã chạy lại dev bằng mã `2026-11-25.1` chưa (các kết quả B cũ ghi bằng mã 22/11 đã lỗi thời).

## 6. File kết quả → mục báo cáo

| Mục báo cáo | File |
|---|---|
| Dữ liệu, kiểm toán | `dataset_audit.json`, `dataset_sha256.txt`, `split_manifest.json` |
| Siêu tham số, CV | `cv_results.csv`, `runtime_config.json`, `versions.json` |
| Validation / chọn k, ngưỡng F2 | `validation_metrics.csv`, `ablation.csv`, `feature_selection_cv.csv`, `feature_sets.json`, `threshold_search.json`, `selection.json` |
| Test (một lần) | `test_metrics.csv`, `test_reference_metrics.csv`, `test_exposure_log.json` |
| F1-macro, MCC (chỉ số phụ) | `secondary_*_metrics.csv` (từ `add_secondary_metrics.py`) |
| Khoảng tin cậy AP | A5: `paired_bootstrap_ap.csv`, `paired_bootstrap_summary.json` |
| Hình | A5: `precision_recall_test.png`, `roc_test.png`, `confusion_matrix_final.png`, `calibration_final.png` |
| Phân tích lỗi, nhóm tuổi/giới | A5: `error_cases.csv`, `subgroups_test.csv` |

## 7. Điều bắt buộc nêu trong báo cáo

- **Test đã từng bị xem:** kết quả test của bản v9 (LightGBM) đã được xem trước khi chuyển sang XGBoost và F2; lần chạy FINAL không phải kiểm định độc lập hoàn toàn.
- **F2 thay F1** (đề cương §4.5) là điều chỉnh có chủ đích của nhóm; F1 vẫn báo cáo.
- **Stacking + Optuna chưa triển khai** (`stacking: false`); không ghi A4 hoàn tất phần này.
- Phiên bản thư viện lấy từ `versions.json` của lần chạy FINAL.

## 8. Lỗi thường gặp

| Triệu chứng | Nguyên nhân / xử lý |
|---|---|
| `Official evaluation authorization remains PENDING` | Cổng release chưa APPROVED (mục 4). Không sửa tay. |
| Nhiều test fail (`enable_categorical`...) | Sai phiên bản thư viện → cài lại theo `reproducibility/requirements-smoke.txt`. |
| `SHA-256 ... khác` / verifier dừng | Không đúng CSV Kaggle gốc hoặc archive bị sửa; tải lại, không tạo split thay thế. |
| `[ERROR] Pha TEST của pipeline B bị khóa` | Đúng thiết kế: test chỉ chạy ở A4. |
| A5 từ chối | Chạy A5 trên A4 smoke/demo mà không có `--allow-smoke`; hoặc dùng sai thư mục A4. |
