# CHANGELOG — phần B5 (kiểm thử, đóng gói, hướng dẫn chạy)

## v5.3 (2026-12-01)
- **Sửa lỗi `check_dev_run.py --official`:** `dataset_audit.json` thật lưu `features` là số nguyên (21), code cũ gọi `len()` trên nó và crash (chỉ lộ ra khi `rows == 253680`, dữ liệu giả không bao giờ chạm tới). Đã sửa; thêm test hồi quy dùng audit kích thước thật (25 test; test đã được xác nhận **fail** trên bản có bug); test `--official` từ chối DEV giả nay kiểm cả stderr/Traceback.
- Báo cáo `REAL_DEV_VERIFICATION_20261201.md`: kiểm chứng kết quả A4 V4 DEV thật (check_dev_run, check_shared_config, crosscheck B–A).

## v5.2 (2026-11-30)
- Sửa lỗi chạy trên Kaggle: `smoke_test.sh` tự đặt `MPLBACKEND=Agg` (biến của notebook Kaggle làm `import matplotlib` lỗi trong venv); thêm 3 mục xử lý lỗi Kaggle vào `RUN_GUIDE_V4.md`.

## v5.1 (2026-11-30)
- `compare_dev_runs.py`: so hai lần chạy DEV độc lập (khác cho phép: run_id/thời gian/nhiễu điểm ≤ 1e-12); thêm 7 kiểm thử (tổng 24 trong `test_b5_tools.py`).
- Báo cáo B6 cho v5: `B6_REVIEW_REPORT_v5.md` (clean-room từ đúng file zip đã giao + tái lập hai lần).

## v5 (2026-11-29) — theo A4 V4 DEV
- Gộp source A4 V4 (bản `final_review_package` 2026-11-29) vào repo; `run_a4_dev.py --subject` của repo **trùng từng byte** `expected_authorization_subject.json`.
- `check_dev_run.py`: kiểm chứng độc lập thư mục kết quả A4 V4 DEV (toàn vẹn + tính lại AP, ngưỡng F2, chỉ số, FINAL, REDUCED, lưới 32 cấu hình, fold, split); in digest manifest để đăng độc lập.
- `check_approval.py` + `templates/A4_DEV_APPROVAL.template.json`: kiểm approval trước khi tốn một lần chạy Kaggle dài; approver không được trùng tác giả.
- `check_shared_config.py --dev-dir`: cấu hình thực nghiệm chung cho V4 (F1-macro/MCC đã có trực tiếp trong `validation_metrics.csv`).
- `make_synthetic_dev_run.py`: lần chạy DEV tổng hợp đủ 32 cấu hình + manifest/lock/inventory để kiểm thử; `test_b5_tools.py`: 17 kiểm thử âm (bắt được sửa `FINAL`/`REDUCED`/dự đoán/điểm CV **kể cả khi kẻ sửa đã tính lại mọi hash**, file `test_*`, cờ held-out, `--official` trên dữ liệu giả, approval sai).
- `verify_lock_consistency.py`: môi trường smoke không mâu thuẫn lock 48 gói của A4 V4.
- `requirements-final.txt` → `reproducibility/requirements-smoke.txt`: provenance V3 của A băm mọi `requirements*.txt` ở gốc repo; file của B5 không được nằm trong tập bị băm.
- Hướng dẫn mới `RUN_GUIDE_V4.md`; `RUN_GUIDE.md` (V3) giữ để hồi quy. Gói review của A lưu ở `v4_package/` (notebook Kaggle, bundle, checksum).
- Smoke test 10 bước: 311 pytest (V3+V4), subject, cổng cấp phép, DEV tổng hợp + 17 kiểm thử âm, hồi quy V3, pipeline B.

## v4 trở về trước
Xem `README`/báo cáo B6 cũ: pytest V3, check_run_dir, check_shared_config (V3), add_secondary_metrics, crosscheck_b_vs_a, pipeline B (khóa test, canonical).
## v5.4 (2026-12-08)
- Sửa lỗi nhúng/import `runlog`: khối nhúng được kiểm bằng `tools/embed_runlog.py --check` trong `research/b_pipeline/tests/smoke_test.sh` (bước này nằm trong smoke của pipeline B, không phải `reproducibility/smoke_test.sh`).
- `CODE_VERSION` lên `2026-12-08.1` (B2/B3 và B4).
- Thêm khối `environment` vào `locked_config.json`.
- Đổi chữ `rule` trong `b4_selected_config.csv` (mô tả quy tắc chọn k). **Lưu ý:** chữ mới chỉ có trong code; báo cáo B4 và file CSV đã sinh trước đó vẫn ghi mô tả cũ. Quy tắc thực tế xem `B4_feature_selection_report.md` §3.
- Thêm log smoke `reproducibility/logs/b5_smoke_v5_4_20261208.log`: PASS (311 test gói A, 25 test công cụ B5, 8 unit test pipeline B, bước `embed_runlog --check`, đối chiếu A4–B).
- Cập nhật README và `RUN_GUIDE_V4.md` §7: ghi lượt exploratory 06/12 và hai lần tiếp xúc test.