# B6 — Review: smoke test toàn pipeline, chạy lại từ đầu (bản v5.1, A4 V4 DEV)

**Ngày:** 30/11/2026 · **Người thực hiện:** B · **Thay cho:** `B6_SMOKE_TEST_REPORT.md` (bản cho V3, giữ để tham chiếu)
**Phạm vi:** dữ liệu **giả** (3.000 dòng, đủ 32 cấu hình tuning thật). Không có CSV Kaggle thật; **không phải kết quả nghiên cứu**.
Protocol V4 vẫn là đề xuất chờ duyệt; FINAL release PENDING; không có held-out scoring ở bất kỳ bước nào.

## 1. Cách chạy lại từ đầu

Thư mục trống → giải nén zip → `python -m venv` mới → `pip install -r reproducibility/requirements-smoke.txt` + `pip install --no-deps -e .` → `pip check` (không lỗi) → `bash reproducibility/smoke_test.sh`.
Linux, Python 3.12.3. **Lưu ý:** A4 DEV chính thức chạy trên Kaggle Python 3.13.18 với lock 48 gói; B6 này chưa kiểm được môi trường đó.
Chạy hai lượt: (a) đúng file zip **v5 đã giao** (khác bản đã kiểm trước đó chỉ ở báo cáo B6 và log: đã `diff`); (b) bản **v5.1** (thêm `compare_dev_runs.py`).

## 2. Kết quả smoke test (10 bước)

| Hạng mục | v5 (zip đã giao) | v5.1 |
|---|---|---|
| Môi trường khớp `requirements-smoke.txt`; không mâu thuẫn lock A4 V4 (10 gói trùng cùng phiên bản) | OK | OK |
| Pytest gói A (V3 295 + V4 16) | 311 passed | 311 passed (43,8 s) |
| Archive split chung: hash, kích thước, rời nhau, phủ 253.680 dòng | OK | OK |
| `run_a4_dev.py --subject` của repo == `expected_authorization_subject.json` | trùng từng byte | trùng từng byte |
| Cổng cấp phép: thiếu approval → dừng và không tạo thư mục; template chưa điền → bị từ chối | đúng | đúng |
| A4 V4 DEV tổng hợp (32 cấu hình) → `check_dev_run.py`, `check_shared_config.py --dev-dir`; `--official` từ chối DEV giả | ĐẠT | ĐẠT |
| Kiểm thử âm `test_b5_tools.py` | 17 passed | **24 passed** |
| Hồi quy V3 (A4→A5 giả, `--official` từ chối, cổng release, F1-macro/MCC) | PASS | PASS (2 test) |
| Pipeline B: 8 unit test, chế độ một file, khóa test, chặn chạy lại, `crosscheck_b_vs_a.py` | PASS | PASS |
| **Tổng** | **REPO SMOKE TEST: PASS (215 s)** | **REPO SMOKE TEST: PASS (209 s)** |

Log: `logs/b6_delivered_zip_smoke_v5_20261130.log`, `logs/b6_clean_room_smoke_v5_1_20261130.log`.

## 3. Tái lập: hai lần chạy A4 V4 DEV độc lập

Cùng dữ liệu giả, cùng môi trường, hai thư mục mới. 23 file mỗi lần.

| Nhóm | Kết quả |
|---|---|
| Giống hệt từng byte (13 file) | `validation_metrics.csv`, `validation_reference_metrics.csv`, `threshold_search.json`, `feature_sets.json`, `feature_rankings.json`, `cv_fold_indices.npz`, `split_indices.npz`, `dataset_audit.json`, `runtime_config.json`, `environment.json`, `versions.txt`, `requirements-lock.txt`, `README.md` |
| Khác nhưng chỉ ở thứ không tất định | `run_id`; thời gian fit/refit (`*_seconds`) trong `cv_results.csv`, `feature_selection_cv.csv`, `feature_selection_folds.json`, `selection.json`; hash của manifest/inventory/lock/log/joblib (kéo theo từ `run_id`) |
| Nhiễu số học | `validation_predictions.npz`: chỉ **Random Forest (B2)** lệch tối đa **1,1·10⁻¹⁶** ở 160/450 điểm (cộng dấu phẩy động, `n_jobs=2`); 9 mô hình còn lại giống hệt từng bit |
| Hệ quả | AP validation, ngưỡng, F2, bộ biến, **FINAL, REDUCED** đều giống hệt giữa hai lần chạy; `compare_dev_runs.py` → **TÁI LẬP ĐẠT** |

Nhiễu 1e-16 nhỏ hơn dung sai 1e-12 của `check_dev_run.py` và không đổi AP ở độ chính xác lưu trữ; nó chỉ có thể đổi lựa chọn nếu hai ứng viên có AP cách nhau cỡ 1e-16 (không xảy ra, trừ A1/A2 là alias cùng điểm số).

## 4. Phát hiện trong lúc làm (đã xử lý)

1. **File của B5 trong gốc repo làm hỏng provenance của A.** Provenance V3 băm mọi `requirements*.txt` ở gốc repo; sửa `requirements-final.txt` làm 16 test của A fail ("A4 source-code identity differs"). File đã chuyển thành `reproducibility/requirements-smoke.txt`.
2. **Môi trường smoke ≠ môi trường chạy thật.** Lock A4 V4 yêu cầu đúng Python 3.13.18; smoke chạy 3.12. Đã ghi rõ trong hướng dẫn; `verify_lock_consistency.py` bảo đảm phiên bản các gói trùng tên không mâu thuẫn lock.
3. **Lock không có `imbalanced-learn`.** Pipeline B (SMOTE/ADASYN) phải chạy ở phiên Kaggle riêng.

## 5. Giới hạn của B6 này

- Chưa chạy trên CSV thật; chưa chạy trên Kaggle/Python 3.13.18; `check_dev_run.py` và `compare_dev_runs.py` chưa từng thấy kết quả thật.
- Dữ liệu giả 3.000 dòng: thời gian chạy, độ nhạy tie-break thật (AP gần nhau) và hành vi bộ nhớ ở 177.576 dòng chưa được kiểm.
- Không unpickle `fitted_models.joblib`; không kiểm `y_true` thật khi thiếu `--data`.

## 6. Checklist B6 trên số liệu thật (nhóm làm khi có CSV và đã duyệt)

- [ ] Nhóm xác nhận: dung sai 1e-12, provenance thay thế, cho phép chạy; approval do người được ủy quyền (không phải tác giả) điền; `check_approval.py` đạt.
- [ ] Cell kiểm thử trên Kaggle PASS; subject in ra == `expected_authorization_subject.json`.
- [ ] Đo thời gian một lần RF xấu nhất (`n_estimators=300`, `max_depth=None`) trên toàn train.
- [ ] A4 DEV Save & Run All, thư mục kết quả mới → `check_dev_run.py --data <CSV> --official` ĐẠT; `check_shared_config.py --dev-dir --official` ĐẠT.
- [ ] Đăng digest `manifest.json` vào nhóm ngay khi chạy xong.
- [ ] Lần chạy 2 (thư mục mới) → `compare_dev_runs.py` → TÁI LẬP ĐẠT.
- [ ] B chạy lại DEV (phiên riêng, `scale_pos_weight`) → `crosscheck_b_vs_a.py` ĐẠT.

**Kết luận B6:** luồng chạy, kiểm tra tự động, cổng cấp phép và tái lập của A4 V4 DEV trên dữ liệu giả **đạt**, kể cả khi chạy lại từ thư mục trống bằng đúng file zip đã giao.
B6 trên số liệu thật phụ thuộc quyết định phê duyệt của nhóm và chưa thực hiện được.
