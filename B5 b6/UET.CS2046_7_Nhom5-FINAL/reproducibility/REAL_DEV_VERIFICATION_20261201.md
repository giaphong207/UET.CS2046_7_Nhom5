# Kiểm chứng của B trên kết quả A4 V4 DEV THẬT (01/12/2026)

**Đối tượng:** `m5_20261130T155758823237Z_abf1b46c8851_A4_V4_DEV.zip` (Archive_2.zip) + gói audit `A4_V4_DEV_POSTRUN_AUDIT_20261201_064736.zip` của A.
**Phạm vi:** chỉ DEV (train/validation). B không đụng held-out. FINAL release vẫn PENDING.

## 1. Toàn vẹn

| Mục | Kết quả |
|---|---|
| SHA-256 ZIP kết quả == `A4_V4_DEV_export_sha256.txt` | `a336e8c2…` khớp |
| Digest `manifest.json` (B tính độc lập) | `9d38e356…19c4` — **trùng** digest manifest mà audit của A ghi |
| `SHA256SUMS` của gói audit | 13/13 khớp |
| Inventory, selection lock, manifest; không file lạ; không file `test*` | đạt |
| Cờ manifest: không dự đoán/đánh giá/chọn lọc dựa trên held-out | đúng |

## 2. Kiểm tra độc lập của B (`check_dev_run.py --official`, `check_shared_config.py --dev-dir --official`)

Cả hai: **ĐẠT** (không có `--data`, nên không kiểm `y_true` và fold với CSV; phần đó nằm trong audit của A, có CSV).
Tính lại từ `validation_predictions.npz`: AP, ROC-AUC, 199 mức F2, ma trận nhầm lẫn, F1-macro, MCC đều khớp `validation_metrics.csv`; lưới 10/10/12 đúng thứ tự, mean CV-AP đúng, cấu hình thắng đúng (B1-00, B2-06, B3-02); fold phủ đủ train; `row_index` = validation của split chung; Python 3.13.18 + lock `6864913e…`; 253.680 dòng, 21 đặc trưng, 177.576/38.052.

## 3. Kết quả validation (đọc từ file thật)

| Mô hình | AP | ROC-AUC | F2 | Recall | Precision | Ngưỡng áp dụng |
|---|---:|---:|---:|---:|---:|---:|
| B0 (dummy) | 0,1393 | 0,500 | 0,447 | 1,000 | 0,139 | 0,01 |
| B1 Logistic | 0,4042 | 0,821 | 0,598 | 0,841 | 0,278 | 0,109 |
| B2 Random Forest | 0,4231 | 0,824 | 0,598 | 0,805 | 0,295 | 0,139 |
| **B3 XGBoost** | **0,4258** | 0,829 | 0,603 | 0,840 | 0,284 | 0,114 |
| A1 (weighted, ngưỡng 0,5) | 0,4248 | 0,828 | 0,599 | 0,792 | 0,303 | 0,5 |
| A2 (A1 + ngưỡng F2) | 0,4248 | 0,828 | 0,603 | 0,831 | 0,288 | 0,4555 |
| A3-15 / A3-10 / A3-5 | 0,4241 / 0,4222 / 0,3583 | | | | | |

- **FINAL (ứng viên) = B3** (AP cao nhất, hơn A2 0,0010); **REDUCED = A3-10** (mất 0,0026 AP so với A2, bỏ 11/21 biến; A3-5 mất 0,066 nên bị loại). A3-21 trùng A2 từng bit.
- Đây là kết quả **thăm dò trên validation** (validation dùng để chọn ngưỡng và ứng viên; CV chọn đặc trưng dùng lại fold của B3, không lồng). Chưa có kết luận ý nghĩa thống kê.
- Lưu ý cho SP2: ở A1/A2 ngưỡng ghi trong `thresholds` là ngưỡng **được tìm** (0,4555); dòng chính của A1 cố ý áp ngưỡng 0,5.

## 4. Đối chiếu B (Kaggle 28/11) với A4 DEV thật (`crosscheck_b_vs_a.py`) — ĐẠT

| | AP (A4) | AP (B) | Δ |
|---|---:|---:|---:|
| B0 | 0,1393 | 0,1393 | 0,0000 |
| B1 | 0,4042 | 0,4039 | −0,0003 (B không tune Logistic) |
| B2 | 0,4231 | 0,4231 | 0,0000 |
| B3 | 0,4258 | 0,4258 | 0,0000 |
| A1 | 0,4248 | 0,4256 | +0,0008 (B dùng `sample_weight`, A dùng `scale_pos_weight`) |

B3 của A và B trùng đến 4 chữ số thập phân, cùng ngưỡng F2 (0,1139) và F2 (0,6033), dù B chạy xgboost 3.4.1 và A chạy 3.2.0. B4 của B chọn k=10 (AP validation 0,4226) cùng hướng với REDUCED = A3-10 (0,4222).
Không cần B chạy lại: phần khác biệt duy nhất (A1) đã được giải thích bằng kiểu weighting.

## 5. Điều kiện nhóm đã đặt vs thực tế (B nêu, không quyết thay nhóm)

| Điều kiện | Tình trạng |
|---|---|
| Chạy bằng **Save & Run All** | Lần chạy là **Interactive** (theo người chạy; không có bằng chứng provider cùng lần chạy). Cần quyết định của nhóm: chấp nhận, hoặc chạy lại bản committed |
| Approval do người **không phải tác giả** ký | Audit của A ghi approver và reference đều là `H` — không phải tên/biên bản cụ thể và có vẻ trùng tác giả. File approval không có trong gói nên B chưa kiểm được |
| Cell kiểm thử Kaggle PASS cùng lần chạy | Log 16 test đứng riêng, không gắn run ID; 295 test là của lần preflight khác |
| Đo thời gian RF xấu nhất | Đã có số thật: DEV mất **10 phút 38 giây**, ~1,57 GiB. (Ước lượng "vài giờ" trước đây của B **sai**; tải thực nhẹ hơn nhiều.) |
| Thư mục kết quả mới, không A5, không held-out | Đúng |

## 6. Việc còn lại trước khi mở FINAL (theo handover của A; B không quyết)

Quyết định của nhóm về Interactive vs committed, provenance thay thế và dung sai 1e-12; xác nhận thẩm quyền approver; gắn log test với run; môi trường cô lập để unpickle `fitted_models.joblib` (chưa ai nạp mô hình); **A5 V3 không đọc được registry V4** nên cần bản A5 tương thích trước khi chấm held-out và chạy 5 cặp bootstrap.

## 7. Giới hạn của kiểm chứng này

Không có CSV: không kiểm `y_true` và fold với nhãn thật (audit của A đã làm). Không unpickle mô hình. Digest manifest do B tính chỉ chứng minh B thấy cùng file mà A đã băm; nó không xác thực người duyệt.
