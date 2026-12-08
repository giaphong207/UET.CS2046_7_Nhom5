# Protocol thực nghiệm V4.0 – Phân loại đái tháo đường trên BRFSS 2015

**Nhóm 5 – UET.CS2046_7 – Research Track**
**Trạng thái:** BẢN NHÁP ĐỂ NHÓM KÝ DUYỆT (2/12/2026; cập nhật 7/12/2026 theo lượt test exploratory 6/12). Các mục đánh dấu **[CHỜ CHỐT]** là đề xuất của QA, chưa phải quyết định của nhóm.
**Người soạn:** D (QA). **Nguồn dựa vào:** gói A4 V4 DEV (A, 29–30/11), audit hậu kiểm của A (1/12), pipeline B (mã 2026-11-25.3, DEV 27/11), baseline C, kết quả kiểm chéo của D.

> Tài liệu này thay thế protocol v1.0. Khi mâu thuẫn với các tài liệu cũ (protocol v1.0, V4 của C, biên bản kickoff), tài liệu này thắng. Mọi con số trong mục 10 là kết quả **validation** của giai đoạn DEV, không phải kết quả cuối.

---

## 1. Mục tiêu và phạm vi

- Bài toán: phân loại nhị phân `Diabetes_binary` trên bộ BRFSS 2015.
- Chỉ số chính: **Average Precision (AP)**. Chỉ số phụ: ROC-AUC, **F2** của lớp dương (β = 2), F1, recall, precision, specificity, MCC, ma trận nhầm lẫn.
- Nghiên cứu mô tả quan hệ trong dữ liệu khảo sát cắt ngang, không dự báo thời điểm mắc bệnh, không suy luận nhân quả, không thay thế chẩn đoán.

## 2. Dữ liệu và nhãn

| Mục | Giá trị |
|---|---|
| File | `diabetes_binary_health_indicators_BRFSS2015.csv` |
| SHA-256 (toàn file) | `19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0` |
| Kích thước | 253.680 dòng × 22 cột (1 nhãn + 21 đặc trưng), 22.738.154 byte |
| Lớp dương | 35.346 dòng (13,9333%) |
| Dòng trùng toàn bộ | 24.206 dòng (trùng cả 22 cột), **giữ nguyên**, không xóa, không bỏ phiếu đa số. Khác "25.772 bản sao" trong báo cáo của B (vector đặc trưng trùng, không xét nhãn) |

**Ý nghĩa nhãn (đã kiểm bằng crosstab hai CSV, ngày 26/11):**

| `Diabetes_012` (3 lớp) | Số dòng | `Diabetes_binary` |
|---|---|---|
| 0 – không đái tháo đường | 213.703 | 0 |
| 1 – tiền đái tháo đường | 4.631 | **0** |
| 2 – đái tháo đường | 35.346 | 1 |

Nhãn dương = **chỉ đái tháo đường**. Tiền đái tháo đường thuộc nhãn 0. Mọi báo cáo, README, slide phải dùng câu: *"nhãn dương là `Diabetes_binary` = 1 trong tập hai lớp gốc, tương ứng lớp 2 (đái tháo đường) của tập ba lớp; tiền đái tháo đường thuộc nhãn 0."* Cấm dùng cách ghi "gộp tiền đái tháo đường và đái tháo đường".

## 3. Chia tập

- Chia phân tầng theo nhãn, seed 42, hai bước: `train_test_split(test_size=0,30)` rồi chia đôi phần còn lại (`test_size=0,50`).
- Kích thước: train 177.576 (24.742 dương), validation 38.052 (5.302 dương), test 38.052 (5.302 dương).
- Kho chuẩn: `shared_split_indices.npz`, SHA-256 `26f95eee418ae5510ce7e2f27369f02cf3385104dadb0b327715ef924c11bae3`.
- Hash mảng (sha256 của byte int64 little-endian): train `5ea5ac1d…`, validation `56cb4605…`, test `d9f14036…`.
- Chỉ số của B (`idx_*.npy`) trùng từng phần tử với kho chuẩn. Mọi thành viên đọc đúng kho này, không tự chia lại.
- Test dành cho giai đoạn FINAL (mục 8). Giai đoạn DEV không được dự đoán hay chấm điểm trên test.
- **Test đã lộ** (xem mục 8, bước 4a): gói cũ của B (LightGBM) đã chấm test trước, rồi lượt exploratory của A ngày 6/12. Không dùng cách ghi "test chưa từng nhìn".

## 4. Môi trường tái lập

- Seed = 42 ở mọi bước ngẫu nhiên.
- Môi trường chính thức: Kaggle Notebook CPU, Python 3.13.18, **khóa 48 gói** theo `requirements-lock.txt` (SHA-256 `6864913e08a80c69a6c8aae333bc7cfeb24e8e3264628d56f6346b827eb4b19d`), gồm numpy 2.4.6, scikit-learn 1.9.1, scipy 1.17.1, xgboost 3.2.0, matplotlib 3.11.2, shap 0.54.1.
- XGBoost chạy CPU (`tree_method="hist"`), không dùng GPU.
- Cấm cài thêm gói (kể cả `imbalanced-learn`, `wrapt`) vào môi trường của A khi chạy chính thức.
- `requirements.txt` của B (sklearn 1.5.2, numpy 2.1.3) và bảng môi trường trong V4 của C (sklearn 1.6.1, xgboost 3.4.1) **không phải** môi trường chính thức; chỉ dùng cho các bản đối chiếu, và phải ghi rõ như vậy.
- Số của B (xgboost 3.4.1) và của A (xgboost 3.2.0) cho B3 giống hệt nhau đến từng ô ma trận nhầm lẫn; ghi nhận như một bằng chứng tái lập, không thay thế môi trường chính thức.

## 5. Các mô hình và cách tinh chỉnh

Tinh chỉnh bằng `StratifiedKFold` 3 fold, shuffle, seed 42, trên **train**, chọn theo AP trung bình; hòa chọn cấu hình đứng trước trong lưới.

| Mã | Mô hình | Lưới |
|---|---|---|
| B0 | Dummy (tỉ lệ lớp) | không |
| B1 | Logistic Regression | 10 giá trị `C` (lbfgs, `max_iter=5000`) |
| B2 | Random Forest | `n_estimators` ∈ {200, 300} × `max_depth` ∈ {8, 12, 16, 20, None} |
| B3 | XGBoost, **không trọng số** | `n_estimators` ∈ {150, 300} × `learning_rate` ∈ {0,05; 0,1; 0,2} × `max_depth` ∈ {4, 6} |
| A1 | B3 + `scale_pos_weight` = N0/N1 | dùng lại siêu tham số B3 |
| A2 | A1 + ngưỡng F2 chọn trên validation | cùng vector xác suất với A1 |
| A3-k | A2 trên k biến chọn bằng gain của XGBoost, k ∈ {21, 15, 10, 5} | chọn biến và mô hình huấn luyện lại; A3-21 chỉ để chẩn đoán |

Tổng cộng 32 cấu hình, 133 lần huấn luyện. B0–B3 là đối chứng **không trọng số**. Số B1, B2, B3 chính thức lấy từ chạy DEV của A.

Lưu ý khi so sánh với B: A1 của B dùng trọng số mẫu (`sample_weight` kiểu balanced), A1 của A dùng `scale_pos_weight`. Hai mô hình khác nhau (AP validation 0,4256 và 0,4248); báo cáo phải ghi rõ số nào của ai.

## 6. Ngưỡng quyết định

- Ngưỡng tối ưu: tối đa hóa **F2** của lớp dương trên validation, lưới 199 điểm `linspace(0,01; 0,99; 199)`, quy tắc `xác suất ≥ ngưỡng`, hòa chọn **ngưỡng nhỏ nhất**.
- Lý do dùng F2 (khác đề cương gốc ghi F1): bỏ sót ca bệnh tốn kém hơn cảnh báo nhầm. F1 vẫn được báo cáo.
- Báo cáo hai quy tắc cho mỗi mô hình: ngưỡng 0,5 và ngưỡng F2 trên validation.
- Ngưỡng chỉ được chọn trên validation rồi khóa. Test không tham gia chọn ngưỡng.
- Lưu ý khi đọc file khóa của A: dòng chỉ số chính của A1 áp ngưỡng 0,5, còn trường `thresholds` ghi ngưỡng đã tìm (A1 = 0,4555). A2 áp ngưỡng đã tìm lên cùng vector xác suất. Không hiểu mọi mục của `thresholds` là ngưỡng đang áp.

## 7. Quy tắc chọn FINAL và REDUCED

- **FINAL** = mô hình có AP validation lớn nhất trong {B1, B2, B3, A2, A3-15, A3-10, A3-5}. Hòa: chọn ít biến hơn, rồi theo thứ tự trong danh sách.
- **REDUCED** = k nhỏ nhất trong {15, 10, 5} thỏa AP(A2) − AP(k) ≤ 0,01 (dung sai số học 1e-12); nếu không có thì REDUCED = A2.
- Chọn theo AP validation, không dùng test.
- Kết quả DEV: FINAL = **B3**, REDUCED = **A3-10**.
- Hệ quả cần ghi trong báo cáo: FINAL trùng B3 nên cặp so sánh FINAL − B3 là so sánh một mô hình với chính nó (hiệu bằng đúng 0).

## 8. Quy trình hai giai đoạn

1. **DEV** (train + validation): tinh chỉnh, huấn luyện, chọn ngưỡng, chọn FINAL/REDUCED. Không chạm test. Kết quả được khóa bằng `manifest.json` và `selection_lock.json` (hash từng file).
2. **Phê duyệt DEV**: file `A4_DEV_AUTHORIZATION.json` gắn với đúng nguồn, dữ liệu, split và môi trường. Sửa một byte nguồn là phải duyệt lại.
3. **QA độc lập**: D chạy `qa/qa_a_dev.py` trên thư mục kết quả DEV và ghi báo cáo.
4. **FINAL** (test): chấm test các mô hình đã khóa, bootstrap, giải thích mô hình. Cần phê duyệt riêng; file reviewer hiện **PENDING**.
   - **4a. Lượt exploratory 06/12/2026**: A đã chạy test, run `m5_20261206T151904191668Z_4165fb65493b`, phạm vi `EXPLORATORY_NOT_INDEPENDENTLY_APPROVED`, quản trị `TEAM_PERMISSION_ONLY_NOT_INDEPENDENT_REVIEW`. D cho phép bằng lời; lời cho phép không nằm trong file bằng chứng nào, file reviewer giữ PENDING, không ký lùi ngày. Trước đó gói Kaggle cũ của B (LightGBM) cũng đã chấm cùng 38.052 chỉ số test. Do đó số test là kết quả báo cáo có ghi chú, không phải ước lượng độc lập.
5. Không dùng kết quả test để chọn hay sửa lại bất cứ thứ gì. Nếu phải chạy lại test, ghi lý do trong báo cáo. Phân tích theo nhóm (giới, tuổi) là mô tả sau khi test đã lộ.

## 9. Giai đoạn FINAL: nội dung phải làm

- Chấm test cho: B0, B1, B2, B3, A1, A2, REDUCED (A3-10), FINAL.
- **Bootstrap ghép cặp** 1.000 lần, cùng các dòng test, seed 42, khoảng 95% theo percentile, bỏ và ghi log các lần lấy mẫu chỉ có một lớp. Năm cặp AP: **B2 − B1, B3 − B1, A1 − B3, REDUCED − A2, FINAL − B3**; ba cặp F2: **A1 − B3 (ngưỡng 0,5), A2 − A1, REDUCED − A2**. Hai alias cùng mô hình phải cho hiệu đúng bằng 0.
- Giải thích: **permutation SHAP** trên 500 dòng test (mẫu cố định seed 42) với 100 dòng nền lấy từ train (không phải TreeSHAP), 4 hoán vị mỗi dòng, thang xác suất lớp dương; **LIME 5.000 nhiễu loạn mỗi ca** (hợp đồng chạy `1000_attempts_5_AP_3_F2_SHAP4_LIME5000`, đã bỏ giá trị 1.000 cũ); 8 ca cục bộ mỗi mô hình; xếp hạng gain chỉ là liên hệ mô hình, không phải nhân quả.
- Phân tích lỗi: ca FN/FP cực trị, kết quả theo nhóm tuổi và giới (kèm số mẫu).
- Trạng thái: lượt exploratory 6/12 của A đã có metrics, bootstrap, SHAP, LIME (kết quả trong gói A, chưa được reviewer độc lập ký). Lượt FINAL chính thức vẫn **PENDING**. **[CHỜ CHỐT]** người viết, người duyệt và hạn (mục 12).

## 10. Kết quả DEV tham chiếu (validation, 38.052 dòng, 5.302 dương)

Nguồn: chạy DEV của A ngày 30/11 (Kaggle, Interactive, 10 phút 38 giây) và audit độc lập của A.

| Mô hình | AP | ROC-AUC | Ngưỡng áp | F2 | Recall | Precision |
|---|---|---|---|---|---|---|
| B0 | 0,1393 | 0,500 | 0,01 | 0,4474 | 1,000 | 0,1393 |
| B1 | 0,4042 | 0,8207 | 0,109 | 0,5983 | – | 0,2779 |
| B2 | 0,4231 | 0,8238 | 0,1387 | 0,5978 | 0,805 | 0,2946 |
| B3 | 0,4258 | 0,8285 | 0,1139 | 0,6033 | 0,840 | 0,2837 |
| A1 (ngưỡng 0,5) | 0,4248 | 0,8279 | 0,5 | 0,5987 | 0,792 | 0,3030 |
| A2 | 0,4248 | 0,8279 | 0,4555 | 0,6032 | 0,831 | 0,2878 |
| A3-15 | 0,4241 | 0,8278 | – | 0,6038 | 0,832 | 0,2880 |
| A3-10 (REDUCED) | 0,4222 | 0,8259 | – | 0,6003 | 0,848 | 0,2769 |
| A3-5 | 0,3583 | 0,7941 | – | 0,5749 | 0,828 | 0,2588 |

Nhận xét đã được audit xác nhận:
- Trọng số lớp **không** tăng AP (A1 thấp hơn B3 0,0010); nó đổi cán cân FN/FP ở ngưỡng 0,5 (recall 0,164 → 0,792, precision 0,561 → 0,303).
- Ngưỡng F2 nâng F2 của B3 từ 0,191 (ngưỡng 0,5) lên 0,603. Đây là so sánh trong mẫu trên validation, không phải ước lượng hiệu quả test.
- Rút gọn xuống 10 biến mất 0,0026 AP (khoảng 0,61%), bỏ 11/21 biến. 10 biến: HighBP, HighChol, CholCheck, BMI, HeartDiseaseorAttack, HvyAlcoholConsump, GenHlth, DiffWalk, Sex, Age. Tập này trùng tập 10 biến của B4 (`b4_locked_config.json`, mã 2026-11-25.3; D so từng tên, trùng 10/10).
- Các mô hình cách nhau rất ít về AP trên validation. Bootstrap ghép cặp của lượt exploratory 6/12 (test đã lộ) cho: B2−B1 +0,0265, B3−B1 +0,0314, A1−B3 −0,0015 (khoảng tin cậy chứa 0), REDUCED−A2 −0,0035 (khoảng tin cậy không chứa 0). Chỉ nói "khác biệt" khi khoảng tin cậy không chứa 0, và ghi rõ test đã lộ; không viết "tốt hơn có ý nghĩa" cho cặp có khoảng chứa 0.
- Chọn biến bằng CV dùng lại các fold của B3 nên chỉ là CV có điều kiện, không phải nested CV.


## 11. Hạn chế phải nêu trong báo cáo

1. Dữ liệu khảo sát cắt ngang, tự báo cáo; nhãn không có thời điểm khởi phát.
2. Test là holdout nội bộ của cùng một khảo sát, không phải kiểm định ngoài, và đã lộ (xem hạn chế 9).
3. Kết quả validation đã được dùng để chọn ngưỡng và mô hình, nên không phải ước lượng không chệch.
4. 24.206 dòng trùng toàn bộ được giữ; một số vector đặc trưng trùng nhau xuất hiện ở nhiều tập (train/val 3.784, train/test 3.689, val/test 1.408 vector). Độ nhạy theo nhóm vector trên train: AP chênh −0,0005 đến −0,001, kết luận không nhạy.
5. Kết quả chỉ trên XGBoost/RF/Logistic với 21 biến; không tuyên bố tổng quát hóa.
6. Run DEV là Interactive, chưa có log nhà cung cấp; chưa có run Save & Run All (xem mục 8 và 12).
7. SHAP ở đây là permutation SHAP; tầm quan trọng không có nghĩa nhân quả.
8. Baseline Xie (SMOTE, MLP…) của C chỉ là phụ lục; vấn đề SMOTE vs SMOTENC vẫn mở.
9. Test đã lộ nhiều lần (gói LightGBM của B, rồi lượt exploratory 6/12 của A); lời cho phép bằng miệng chưa có bằng chứng ghi lại; metadata permission của A còn lệch (3 giá trị SHA, `granted_at_utc` null). Số test chỉ mang tính mô tả.

## 12. Vai trò và kiểm tra QA

| Việc | Người | Công cụ |
|---|---|---|
| Kiểm nhãn và dữ liệu | D | `qa/qa_label_check.py`, `qa/qa_baseline.py` |
| Kiểm thư mục DEV | D | `qa/qa_a_dev.py` (cần ZIP kết quả gốc SHA `a336e8c2…c596d` và file duyệt) |
| Kiểm FINAL | D | `qa/qa_a_run.py` điều chỉnh cho V4 khi có mã FINAL |
| Cross-check B, C | D | `qa/qa_baseline.py`, `check_dev_run.py` của B |
| Nhật ký AI (SP3) | cả nhóm, D tổng hợp | theo mẫu đề bài Mục II.2.2, 11 trường |

Test của công cụ QA: `python -m pytest qa -q` (51 test, dữ liệu tổng hợp). `qa/qa_a_dev.py` đã chạy trên kết quả DEV thật: 76 PASS, 2 WARN, 0 FAIL, 28 INFO (`docs/qa_a_dev_report.json`).