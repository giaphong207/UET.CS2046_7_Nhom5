# Hướng dẫn chạy và tái lập (B5) — A4 V4 DEV, bản FINAL theo gói A

**Gói tương ứng:** `UET_CS2046_7_Nhom5-FINAL_B5_v5_4.zip` · commit `<git log -1 --format=%H>` · tag `B5_v5.4` (điền khi nộp).

**Trạng thái:** Protocol V4 vẫn là *đề xuất chờ nhóm duyệt*. Lần chạy này chỉ là **A4 V4 DEV**: CV, huấn luyện, validation, chọn đặc trưng, chọn FINAL/REDUCED,
xuất mô hình và `manifest.json` trên **177.576 train + 38.052 validation**. Không chấm held-out, không chạy A5 chính thức. **FINAL release = PENDING.**
Pipeline B (`research/b_pipeline`) chỉ là đối chứng ở pha DEV; pha TEST của B bị khóa.

## 1. Ba môi trường (đừng nhầm)

| Mục đích | Môi trường | Ghi chú |
|---|---|---|
| **A4 DEV chính thức** | Kaggle, **Python 3.13.18**, Linux x86_64, `v4_support/requirements-lock.txt` (48 gói, SHA-256 `6864913e…`) | `dev_v4.environment()` dừng nếu Python hoặc bất kỳ gói nào lệch lock |
| Smoke test B5 | Python ≥ 3.11 + `reproducibility/requirements-smoke.txt` (cố ý nằm ngoài gốc repo: provenance V3 của A băm mọi `requirements*.txt` ở gốc) | Cùng phiên bản với lock cho 10 gói trùng tên (`verify_lock_consistency.py` kiểm); thêm `imbalanced-learn` cho pipeline B |
| Pipeline B (đối chứng) | Lock của A + `pip install imbalanced-learn==0.14.2` ở **phiên riêng** | Lock không có imbalanced-learn; không sửa môi trường chạy A4 |

## 2. Trước khi chạy trên Kaggle (checklist)

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r reproducibility/requirements-smoke.txt && python -m pip install --no-deps -e .
bash reproducibility/smoke_test.sh                 # ~8–10 phút; phải kết thúc "REPO SMOKE TEST: PASS"
```

1. **Subject.** `python research/lead_modeling/a4_a5/scripts/run_a4_dev.py --subject` phải **trùng từng byte** `reproducibility/expected_authorization_subject.json`
   (smoke bước 5 kiểm). Hiện tại: protocol `e98b23f9…`, source `2d60a11a…`, lock `6864913e…`, CSV `19f367e3…`, archive split `26f95eee…`, scope `DEV_TRAIN_VALIDATION_ONLY`.
2. **Approval.** Người **được ủy quyền, không phải tác giả code** điền `templates/A4_DEV_APPROVAL.template.json` (approver, approved_at có múi giờ, reference biên bản; không sửa phần `subject`).
   Kiểm trước khi tải lên Kaggle: `python reproducibility/check_approval.py --approval <file> --author <tên tác giả>`.
   Chỉ tạo approval **sau khi nhóm xác nhận**: (a) dung sai REDUCED 1e-12; (b) bằng chứng provenance thay thế; (c) cho phép chạy DEV.
3. **Điều kiện nhóm đã nêu:** cell kiểm thử trên Kaggle PASS và subject in ra khớp; đo thời gian một lần RF xấu nhất (`n_estimators=300`, `max_depth=None`) trên toàn train; thư mục kết quả **mới**.

## 3. Chạy trên Kaggle

Dùng `v4_package/kaggle/A4_V4_DEV_Kaggle.ipynb` cùng `a4_v4_source_bundle.zip` và `checksums.json` (nguyên trạng, không sửa). Chạy bằng **Save Version → Save & Run All**
(papermill timeout 43.200 s = 12 giờ). Đo thật ở lần DEV Interactive 30/11: **10 phút 38 giây**, RAM tiến trình báo cáo ≈ 1,57 GiB. Approval đưa vào dưới dạng input chỉ-đọc. Ghi lại: saved-version ID và URL, sha256 của notebook, định danh input (dataset slug + version),
`execution.log`, đầu ra `pip freeze`. **Không bịa session ID** nếu Kaggle không cung cấp.

## 4. Sau khi chạy (kiểm chứng độc lập)

```bash
R=<thư mục kết quả A4 DEV đã tải về>
python reproducibility/check_dev_run.py --dev-dir $R --data <diabetes_binary_...csv> --official
python reproducibility/check_shared_config.py --dev-dir $R --official
```

`check_dev_run.py` không nạp mô hình; nó tính lại từ `validation_predictions.npz` và `cv_results.csv`: toàn vẹn (inventory, lock, manifest, không có file `test`), AP, ngưỡng F2
(lưới 199, hòa → ngưỡng nhỏ nhất), ma trận nhầm lẫn, F1-macro, MCC, FINAL (AP → ít biến → thứ tự), REDUCED (k nhỏ nhất thỏa AP(A2) − AP(k) ≤ 0,01 + 1e-12, không có → A2),
lưới 10/10/12 theo đúng thứ tự, cấu hình thắng, fold = `StratifiedKFold(3, shuffle, 42)`, `row_index` = validation của split chung. **Ngay khi chạy xong**, đăng
dòng `manifest.json sha256 (ĐĂNG ĐỘC LẬP VÀO NHÓM)` vào nhóm: manifest tự chứng nhận nên cần một bản digest nằm ngoài kết quả.

**Kiểm chứng tái lập (khuyến nghị, tốn thêm một lần chạy):** chạy A4 DEV lần 2 vào thư mục mới, cùng môi trường, rồi
`python reproducibility/compare_dev_runs.py RUN_1 RUN_2` → phải ra `TÁI LẬP ĐẠT`. Cho phép khác: `run_id`, thời gian chạy/fit, và nhiễu ≤ 1e-12 ở điểm dự đoán Random Forest
(`n_jobs=2`; trên dữ liệu giả đo được 1,1e-16). Mọi file chỉ số, ngưỡng, bộ biến, FINAL/REDUCED phải giống hệt.

## 5. Đối chiếu B với A (DEV)

B chạy lại DEV ở phiên riêng rồi: `python reproducibility/crosscheck_b_vs_a.py --b-dir <B2_B3 mới> --a4-dir $R`.
Lưu ý: A1 của B hiện dùng `sample_weight` balanced, còn A1 của A dùng `scale_pos_weight = N0/N1` theo từng lần fit → chỉ so sánh B0–B3 cho đến khi B chuyển A1/B4 sang `scale_pos_weight`.

## 6. File kết quả → mục báo cáo

| Mục | File |
|---|---|
| Dữ liệu, kiểm toán | `dataset_audit.json`, `runtime_config.json` (protocol đã dùng), `split_indices.npz` |
| Lưới 32 cấu hình, CV | `cv_results.csv`, `selection.json` (`selected_configs`), `cv_fold_indices.npz` |
| Chọn đặc trưng | `feature_selection_cv.csv`, `feature_selection_folds.json`, `feature_rankings.json`, `feature_sets.json` |
| Validation (đủ AP, ROC-AUC, F1, F1-macro, F2, MCC, Recall, Precision, Specificity) | `validation_metrics.csv`, `validation_reference_metrics.csv` (ngưỡng 0,5), `threshold_search.json`, `validation_predictions.npz` |
| FINAL / REDUCED | `selection.json`, `selection_lock.json` |
| Provenance | `manifest.json`, `artifact_inventory.json`, `environment.json`, `versions.txt`, `execution.log` |

## 7. Điều bắt buộc nêu trong báo cáo

- Test đã bị tiếp xúc hai lần: bản v9 (LightGBM) của B và lượt **exploratory 06/12/2026** của A (run `m5_20261206T151904191668Z_4165fb65493b`, phạm vi `EXPLORATORY_NOT_INDEPENDENTLY_APPROVED`, chưa duyệt độc lập; kết quả không nằm trong gói này). V4 DEV không chấm held-out; file reviewer vẫn PENDING và FINAL release vẫn PENDING.
- Nhãn `Diabetes_binary = 1` tương ứng **chỉ** `Diabetes_012 = 2` (S9); tiền đái tháo đường được mã hóa 0.
- Ngưỡng F2 thay F1 là điều chỉnh có chủ đích; dung sai REDUCED 1e-12 cần được nhóm xác nhận rõ ràng (cờ `reduced_numeric_tolerance_requires_explicit_team_confirmation`).
- CV không lồng: cấu hình B3 và việc chọn k cùng dùng các fold của train; chọn FINAL/REDUCED/ngưỡng dùng validation.
- Stacking + Optuna (A4 trong bảng task cũ) không được triển khai.
- Phiên bản thư viện và digest manifest lấy từ lần chạy FINAL DEV, không từ máy cá nhân.

## 8. Lỗi thường gặp

| Triệu chứng | Nguyên nhân / xử lý |
|---|---|
| `ValueError: Key backend: 'module://matplotlib_inline.backend_inline' is not a valid value` khi pytest/import matplotlib | Kaggle đặt `MPLBACKEND` cho notebook nhưng venv không có `matplotlib_inline`: `export MPLBACKEND=Agg` trước khi chạy (`smoke_test.sh` đã tự đặt) |
| `Error in sitecustomize … No module named 'wrapt'` | Vô hại (sitecustomize của Kaggle nhìn thấy venv); không cài `wrapt` vào môi trường đã khóa |
| `python -m venv` lỗi `ensurepip` | Python của Kaggle không có ensurepip: `python -m venv --without-pip /tmp/venv` rồi `python -m pip --python /tmp/venv/bin/python install ...` |
| `PermissionError` về authorization | Approval thiếu/sai: chạy `check_approval.py`; không sửa `subject` bằng tay |
| `Environment mismatch` | Không phải Python 3.13.18 hoặc gói lệch lock → dựng lại môi trường theo lock |
| `Output directory exists` | Chủ ý: mỗi lần chạy dùng thư mục mới, không ghi đè |
| `check_dev_run.py` báo `[LỖI] AP/ngưỡng/FINAL tính lại` | Kết quả không khớp tính lại độc lập: **không sửa tay**; điều tra, chạy lại vào thư mục mới |
| `--official` từ chối | CSV, split, Python hoặc lock không phải bản chuẩn |

## 9. Giới hạn của B5 (nói rõ)

Smoke/kiểm thử dùng dữ liệu giả 3.000 dòng (đủ 32 cấu hình thật); `check_dev_run.py` và `check_shared_config.py` đã chạy thêm trên kết quả A4 DEV thật (xem `REAL_DEV_VERIFICATION_20261201.md`). Smoke chạy Python 3.12 (A4 DEV chính thức 3.13.18). `check_dev_run.py` không unpickle `fitted_models.joblib`
và chỉ kiểm `y_true` thật khi có `--data`. Digest manifest không thay thế chữ ký của người duyệt.
