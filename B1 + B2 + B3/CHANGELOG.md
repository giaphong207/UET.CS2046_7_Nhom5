# CHANGELOG

## 2026-12-02 (tài liệu và kết quả; mã vẫn `2026-11-25.3`)
- Thêm kết quả DEV 28/11 (Kaggle, mã 25.3) vào `report/results/B2_B3` và `B4` (có `run_log_dev.txt`); dựng lại hình `report/figures/B2_B3`, `B4`. So với DEV 22/11: `val_metrics.csv` 14/14 dòng và toàn bộ CSV của B4 giống hệt; khác ở SMOTE/ADASYN, ablation (fold-local) và nghiệm phụ 3 lớp.
- Sửa lệch số liệu trong README và báo cáo B2/B3, B4: mã `22.1`/`24.1` → `25.3`; thời gian dev `1.903 giây` → `1.665 giây` (B2/B3) và `241 giây` (B4); bỏ tham chiếu tới `kaggle_log_dev_xgboost*.txt` và `archive_lightgbm_run/` (không có trong repo); cập nhật bảng ablation, ma trận chiến lược, 3 lớp; trạng thái test (pha test của B bị khóa, held-out ở A4/A5).
- **Sửa lỗi Kaggle/venv:** `b1_eda.py`, `make_report_figures.py`, `b4_feature_selection.py` đặt `MPLBACKEND=Agg` *trước* `import matplotlib` (biến `MPLBACKEND=module://matplotlib_inline...` của Kaggle làm `import matplotlib` ném `ValueError` trong venv; `matplotlib.use("Agg")` đặt sau import không cứu được). Smoke test mô phỏng đúng biến này. Không đổi kết quả tính toán nên `CODE_VERSION` giữ `2026-11-25.3`.
- `requirements.txt` ghim trùng lock A4 V4 (numpy 2.4.6, scikit-learn 1.9.1, xgboost 3.2.0, ...), thêm `imbalanced-learn==0.14.2`; ghi rõ kết quả 28/11 chạy trên Kaggle mặc định.

## 2026-11-25.3
- **Sửa lỗi chạy trên Kaggle/Colab notebook:** dán `b2_b3_pipeline.py` vào một ô gây `ModuleNotFoundError: No module named 'runlog'` (từ 24.1 script import `runlog.py` nằm ngoài). Nay `runlog` được **nhúng sẵn** vào `b2_b3_pipeline.py` và `b4_feature_selection.py` (khối giữa `BEGIN/END EMBEDDED runlog`, sinh bởi `tools/embed_runlog.py`; `--check` kiểm đồng bộ) → mỗi script chạy được **một mình**; nếu có `code/runlog.py` bên cạnh thì dùng file đó.
- `runlog._Tee` bọc luồng `sys.stdout` hiện tại (ipykernel trong notebook; trước đó bọc `sys.__stdout__` nên log không hiện trong ô) và ủy quyền thuộc tính còn lại.
- Smoke test chạy ở chế độ "một file": xóa `runlog.py`, chạy B2/B3 bằng `exec` không có `__file__` (mô phỏng ô notebook).

## 2026-11-25.2
- **Nghiệm phụ 3 lớp:** điều kiện thẳng hàng nay là `Diabetes_012 == 2 <=> Diabetes_binary == 1` (S9 Label Audit), thay cho `> 0` (sai: coi nhãn nhị phân là gộp lớp 1+2); đồng thời bắt buộc 21 cột đặc trưng trùng **tên, thứ tự và giá trị** từng dòng. Kết quả ghi `aux_3class_alignment.json` (lý do nếu không thẳng hàng + crosstab 3 lớp × nhị phân).
- **Ablation tiền xử lý (raw/dedup/majority) fold-local:** biến thể chỉ áp dụng lên phần train của từng fold; fold đánh giá giữ dữ liệu và nhãn gốc; các biến thể dùng chung bộ fold. Trước đó CV chạy trên dữ liệu đã dedup/relabel nên cả fold đánh giá bị biến đổi.
- Thêm `tests/test_pipeline_units.py` (8 test) và file 3 lớp giả trong smoke test, nhánh 3 lớp lần đầu được chạy trong smoke.
- Kết quả DEV mã 22/11 chuyển vào `report/results/_archive_code_2026-11-22/`; báo cáo B2/B3 và B4 gắn nhãn BẢN NHÁP. **Chưa có kết quả DEV mới** (cần CSV thật): phải chạy lại B2/B3 và B4.

## 2026-11-25.1 (B5: FINAL theo gói A)
- Pha TEST của pipeline B bị khóa mặc định (`B_ALLOW_TEST=1` chỉ cho smoke test dữ liệu giả): test chỉ chạy một lần ở A4.
- `runlog.check_canonical`: đối chiếu SHA-256 CSV và hash split với bản chuẩn của nhóm; `B_CANONICAL=1` dừng nếu lệch; `B_SHARED_NPZ` so từng phần tử với `shared_splits`.
- Chạy được trong môi trường FINAL (`requirements-final.txt`).

## 2026-11-24.2
- **Sửa lỗi SMOTE/ADASYN:** `encode()` trước đây chỉ coi cột *không phải số* là rời rạc; BRFSS mã hóa số nên bước làm tròn (L3, đề cương §4.4) là no-op và SMOTE/ADASYN nội suy ra giá trị lẻ cho biến nhị phân. Nay mọi cột có giá trị nguyên đều được làm tròn lại. Kết quả `grid_model_x_resample.csv` của SMOTE/ADASYN trước đó **không hợp lệ** (class_weight/none/undersample không bị ảnh hưởng).
- Ablation tiền xử lý (raw/dedup/majority) giờ tạo biến thể **chỉ từ TRAIN chính** (trước: từ toàn bộ dữ liệu rồi chia lại, bỏ phiếu đa số dùng cả nhãn val/test).
- Nghiệm phụ 3 lớp chỉ dùng TRAIN chính, và chỉ chạy nếu file 3 lớp thẳng hàng dòng-với-dòng với file nhị phân.
- `locked_config.json` (B2/B3) lưu thêm `idx_sha256`; B4 đối chiếu SHA-256 dữ liệu + idx với B2/B3 ở cả DEV và TEST (TEST: bắt buộc, không tự tách idx).

## 2026-11-24.1
- Mã băm dữ liệu: SHA-256 **toàn file** (trước: 1 MB đầu). `locked_config.json` cũ không còn hợp lệ → chạy lại `B_PHASE=dev` trước khi khóa.
- Thêm `code/runlog.py`: ghi `run_log_<phase>.txt` (stdout + module `logging`) vào `report/results/B2_B3/` và `B4/`.
- `FAST` đọc từ biến môi trường `B_FAST=1` (không cần sửa code để smoke test).
- Ghi chú chính thức: ngưỡng F2 là điều chỉnh có chủ đích so với đề cương §4.5 (F1).
- Thêm `tests/smoke_test.sh`, `tests/make_synthetic.py`, `data/README.md`.

## 2026-11-22.1
- Bản dev đầu tiên với XGBoost (thay LightGBM).
