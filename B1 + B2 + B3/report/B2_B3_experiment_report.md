> **Đã cập nhật theo kết quả DEV 28/11 (mã `2026-11-25.3`, Kaggle).** Kết quả DEV cũ (mã 22/11) lưu ở `report/results/_archive_code_2026-11-22/` (không dùng). Test của pipeline B bị khóa: bản FINAL là gói A (A4 → A5).

# B2/B3 – Thiết kế thực nghiệm & Kết quả (nền SP2)

**Phụ trách:** Thành viên B (Data & Pipeline) — đồng sở hữu kết quả với A (mô hình) và C (baseline)
**Trạng thái:** bước **DEV đã chạy lại 28/11** (CV trên train và đánh giá trên validation, mã `2026-11-25.3`, mô hình boosting = **XGBoost**). So với bản 22/11: **14/14 dòng `val_metrics` giống hệt**, siêu tham số giống hệt; chỉ đổi SMOTE/ADASYN (sửa làm tròn cột nguyên), ablation (fold-local) và nghiệm phụ 3 lớp (chỉ TRAIN, điều kiện `Diabetes_012 == 2`). **Bước TEST của pipeline B bị khóa**: held-out chỉ đánh giá ở A4/A5 (FINAL release đang PENDING theo quyết định nhóm), nên các mục «chờ test» thuộc A5. **Cấu hình pipeline B:** Logistic và Decision Tree để tham số mặc định (đối chứng); baseline chính thức B0–B2 và B3 theo V4 do A4 tune (xem §8b).
**Môi trường (lần chạy 28/11):** Kaggle Notebook (CPU), ảnh Kaggle mặc định (Python 3.13, xgboost 3.4.1; **không** dùng bản ghim), seed = 42, N_FOLDS = 3, XGBoost (`tree_method=hist`) + imbalanced-learn; bước dev chạy 1.665 giây (≈ 28 phút).
**Cơ sở học thuật:** `report/SP1_survey_report.md` (SP1) + `report/references.bib`
**Mã nguồn:** `code/b2_b3_pipeline.py` · Số liệu gốc: `report/results/B2_B3/` · Nhật ký: `report/results/B2_B3/run_log_dev.txt` · Kết quả DEV cũ 22/11 (không dùng): `report/results/_archive_code_2026-11-22/`
**Biểu đồ:** `report/figures/B2_B3/b2b3_*.png` (sinh bằng `code/make_report_figures.py`; các hình cần test sẽ có sau bước test)

## 1. Protocol đánh giá (chuẩn hóa, cả 4 thành viên cùng áp dụng)

- **Dữ liệu:** giữ đủ **253.680 dòng** (không dedup, không đổi nhãn). Split stratified 70/15/15, seed 42: **177.576 / 38.052 / 38.052**; tỷ lệ lớp bệnh 0,1393 ở cả ba tập.
- **Quy trình:** **dev** (không chạm test): tune, ablation, ma trận chiến lược, độ nhạy nhóm vector trùng, chọn ngưỡng trên VAL → khóa `locked_config.json`. **Pha test của pipeline B bị khóa** (`B_ALLOW_TEST`): held-out chỉ chạy một lần ở A4/A5 theo bản FINAL của nhóm.
- **Đối chứng và cải tiến tách bạch (đề cương §4.4):** B0 Dummy, B1 Logistic, B1b Decision Tree, B2 Random Forest, B3 XGBoost đều **không trọng số**. **A1** = XGBoost (thêm Stacking để tham khảo) + chiến lược mất cân bằng đã chọn. **A2** = A1 + ngưỡng F2 (cột `threshold_rule`). **A3** = A2 + đặc trưng rút gọn (B4).
- **Chỉ số chính: AP (Average Precision)**, phù hợp dữ liệu mất cân bằng 86/14 và không đổi theo ngưỡng. Accuracy chỉ báo cáo tham chiếu.
- **Ngưỡng quyết định:** so hai ngưỡng: 0,5 và **ngưỡng tối đa F2 lớp bệnh (β = 2) chọn trên validation rồi khóa trước khi test**. Test không dùng để chọn bất kỳ tham số nào.
- **Lưới ngưỡng F2:** 199 mức từ 0,01 đến 0,99 (`np.linspace`, bước ≈ 0,00495), dùng chung cho cả nhóm. Khi hai ngưỡng cho cùng F2 thì lấy **ngưỡng nhỏ hơn**.
- **Mốc tham chiếu cho F2:** bộ phân loại "đoán tất cả là bệnh" có recall = 1 và F2 = 5π/(1+4π) = 0,447 (π = 0,1393). F2 của mô hình phải đọc so với mốc này.
- **Chọn chiến lược mất cân bằng:** trên CV 3-fold của train, lấy AP cao nhất trong nhóm F1-macro ≥ max − 0,01, tie-break theo recall lớp bệnh (đánh giá ở ngưỡng 0,5).
- **Siêu tham số:** GridSearch 3-fold phân tầng trên train, chọn theo AP, **không trọng số lớp**; dùng chung cho B3 và A1.
- **Tái lập:** DEV chạy lại 28/11 (mã 25.3) so với 22/11 (mã 22.1): `val_metrics.csv` 14/14 dòng và `hyperparams_search.csv` giống hệt; toàn bộ CSV của B4 giống hệt (max|Δ| = 0). Khác: SMOTE/ADASYN, ablation, 3 lớp (xem §2, §3, §6). Nhật ký: `report/results/B2_B3/run_log_dev.txt`. B3 của B trùng B3 của A4 DEV (xgboost 3.2.0) đến 4 chữ số (AP validation 0,4258, cùng ngưỡng 0,1139).
- **Ý nghĩa thống kê (bước test):** paired bootstrap 1.000 lần trên cùng tập test → 95% CI cho chênh lệch AP; chỉ kết luận "đáng kể" khi CI không chứa 0.

## 2. Tiền xử lý (B3)

**Protocol:** giữ đủ dữ liệu gốc. Lý do: mỗi dòng BRFSS là một người trả lời khảo sát, nên các dòng giống hệt nhau có thể là những người khác nhau có cùng câu trả lời, không nhất thiết là lỗi nhập liệu (đề cương §4.1 cũng không cho xóa mọi dòng trùng).

Thống kê trên 253.680 dòng (`data_quality_stats.csv`):

| Chỉ tiêu | Giá trị |
|---|---:|
| Vector đặc trưng khác nhau | 227.908 |
| Dòng là bản sao theo đặc trưng | 25.772 (10,16%) |
| Nhóm vector giống hệt nhưng nhãn khác nhau | 1.566 nhóm, gồm 5.218 dòng (2,06%) |
| Dòng bị đổi nhãn nếu bỏ phiếu đa số (hòa → nhãn 0) | 1.640 (0,65%) |

Ablation một yếu tố (CV 3-fold trên train, mô hình thăm dò là Logistic không resample). **Fold-local:** dedup/bỏ phiếu đa số chỉ áp dụng lên phần TRAIN của từng fold; fold đánh giá giữ nguyên dữ liệu và nhãn gốc; ba biến thể dùng chung bộ fold.

| Cấu hình | Số dòng train dùng (TB/fold) | CV-AP ± sd | ΔAP | CV-AUC |
|---|---:|---:|---:|---:|
| raw (không dedup, giữ nhãn) | 118.384 | 0,4065 ± 0,0041 | +0,0000 | 0,8225 |
| dedup (giữ nhãn) | 110.616 | 0,4065 ± 0,0041 | +0,0000 | 0,8224 |
| noise-majority (không dedup) | 118.384 | 0,4065 ± 0,0040 | +0,0000 | 0,8226 |

- Chênh AP giữa ba cấu hình **dưới 0,0001** (4 chữ số thập phân giống nhau), nhỏ hơn rất nhiều so với độ lệch chuẩn qua fold (≈ 0,004). **Không có bằng chứng** dedup hay bỏ phiếu đa số giúp ích, nên giữ dữ liệu gốc.
- **Thay đổi so với bản 22/11:** bản cũ (dedup 0,4053; bỏ phiếu 0,4059) đánh giá trên fold *cũng đã bị dedup/đổi nhãn*; nhiều khả năng khoảng chênh đó đến từ cách đo, vì bản fold-local (fold đánh giá nguyên vẹn, đúng Protocol V4) không còn chênh.

## 3. Ma trận mô hình × chiến lược mất cân bằng (CV 3-fold trên train, AP)

| Mô hình | none | class_weight | SMOTE | ADASYN | undersample |
|---|---|---|---|---|---|
| Dummy B0 | 0,1393 | — | — | — | — |
| Logistic (B1) | 0,4065 | 0,4050 | 0,4038 | 0,4029 | 0,4051 |
| Decision Tree (B1b) | 0,1895 | 0,1849 | 0,1885 | 0,1892 | 0,2021 |
| Random Forest (B2)¹ | 0,4304 | 0,4233 | 0,4216 | 0,4186 | 0,4265 |
| **XGBoost (B3/A1)¹** | 0,4365 | **0,4360** | 0,4294 | 0,4253 | 0,4297 |
| Stacking RF+XGB | 0,4358 | 0,4356 | 0,2933 | 0,2908 | 0,4298 |

¹ **Siêu tham số (đề cương §4.3):** GridSearch 3-fold phân tầng trên train, chọn theo AP, **không trọng số**, khóa trước khi chạy ma trận (`hyperparams_search.csv`): XGBoost `n_estimators=150, learning_rate=0,10, max_depth=4` (CV-AP 0,4365; lưới 12 cấu hình: `n_estimators` {150, 300} × `learning_rate` {0,05; 0,1; 0,2} × `max_depth` {4, 6}); Random Forest `n_estimators=300, max_depth=12` (CV-AP 0,4304). Logistic và Decision Tree dùng tham số mặc định (xem §8b). **Lưu ý:** hai tham số tốt nhất của XGBoost (`n_estimators=150`, `max_depth=4`) đều nằm ở **biên nhỏ nhất của lưới**, nên giá trị tối ưu có thể nằm ngoài lưới.

Độ lệch chuẩn qua fold nằm trong khoảng 0,0008–0,0072 (`grid_model_x_resample.csv`).

**Chiến lược được chọn: `class_weight`** (CV-AP 0,4360, recall lớp bệnh 0,7954).

Các đọc chính:
- (i) `class_weight` nâng recall lớp bệnh của XGBoost từ 0,167 (none) lên 0,795 ở ngưỡng 0,5, AP gần như không đổi (−0,0005; trong phạm vi sai số).
- (ii) SMOTE và ADASYN **không vượt** `class_weight` về AP (0,4294 và 0,4253 so với 0,4360), trong khi chậm 2,5–7,9 lần (8,3 s và 26,1 s so với 3,3 s). Số SMOTE/ADASYN đã được sửa so với 22/11: nay làm tròn các cột nguyên (nhị phân/thứ bậc) sau khi tổng hợp, đúng đề cương §4.4.
- (iii) `undersample` nhanh nhất (1,3 s), recall 0,795 nhưng AP thấp hơn 0,0063.
- (iv) Stacking với SMOTE/ADASYN rơi xuống 0,2933 và 0,2908 (so với 0,4358 khi không resample): **bất thường, chưa xác định nguyên nhân**. Stacking không thuộc protocol V3/V4 nên **không dùng để chọn FINAL**; các dòng này chỉ ghi nhận.
- (v) Stacking với `class_weight` có recall chỉ 0,150 ở ngưỡng 0,5: có thể do `class_weight` chỉ áp cho các mô hình cơ sở, còn meta-learner (Logistic) không có `class_weight` nên nhiều khả năng đưa xác suất về gần tần suất gốc (chưa kiểm chứng bằng thí nghiệm riêng).
- (vi) Quy tắc chọn chiến lược đánh giá ở **ngưỡng 0,5**, nên `class_weight` thắng nhờ recall. Xem §4: sau khi chọn ngưỡng F2 trên VAL thì lợi thế này gần như biến mất.

## 4. Kết quả trên VALIDATION (fit trên train, chưa chạm test)

| Cấu hình | Ngưỡng | AP | AUC | Recall | Precision | F2 | F1-macro | MCC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| B0 Dummy | F2 (VAL) 0,0100 | 0,1393 | 0,500 | 1,000 | 0,139 | 0,447 | 0,122 | 0,000 |
|  | 0,5 | 0,1393 | 0,500 | 0,000 | 0,000 | 0,000 | 0,463 | 0,000 |
| B1 Logistic | F2 (VAL) 0,1090 | 0,4039 | 0,821 | 0,836 | 0,281 | 0,599 | 0,599 | 0,344 |
|  | 0,5 | 0,4039 | 0,821 | 0,162 | 0,537 | 0,188 | 0,587 | 0,240 |
| B1b Decision Tree | F2 (VAL) 0,4010 | 0,1923 | 0,600 | 0,337 | 0,289 | 0,326 | 0,595 | 0,191 |
|  | 0,5 | 0,1923 | 0,600 | 0,337 | 0,289 | 0,326 | 0,595 | 0,191 |
| B2 Random Forest | F2 (VAL) 0,1387 | 0,4231 | 0,824 | 0,805 | 0,295 | 0,598 | 0,616 | 0,352 |
|  | 0,5 | 0,4231 | 0,824 | 0,105 | 0,592 | 0,126 | 0,552 | 0,208 |
| B3 XGBoost (không trọng số) | F2 (VAL) 0,1139 | 0,4258 | 0,829 | 0,840 | 0,284 | 0,603 | 0,602 | 0,349 |
|  | 0,5 | 0,4258 | 0,829 | 0,164 | 0,561 | 0,191 | 0,590 | 0,251 |
| **A1 XGBoost + class_weight** | F2 (VAL) 0,4604 | 0,4256 | 0,828 | 0,829 | 0,290 | 0,604 | 0,610 | 0,353 |
|  | 0,5 | 0,4256 | 0,828 | 0,792 | 0,304 | 0,600 | 0,626 | 0,359 |
| A1 Stacking + class_weight | F2 (VAL) 0,1090 | 0,4274 | 0,828 | 0,832 | 0,288 | 0,604 | 0,607 | 0,352 |
|  | 0,5 | 0,4274 | 0,828 | 0,146 | 0,568 | 0,171 | 0,579 | 0,238 |

Các đọc chính:
- **Sau khi chọn ngưỡng F2 trên VAL, B3 (không trọng số) và A1 (class_weight) gần như trùng nhau:** AP 0,4258 so với 0,4256, F2 0,603 so với 0,604. Khác biệt chủ yếu ở ngưỡng 0,5 (F2 0,191 → 0,600). Nói cách khác, `class_weight` phần lớn chỉ **dịch ngưỡng** về vùng tối ưu của F2 (ngưỡng F2 của B3 là 0,1139, của A1 là 0,4604); nên báo cáo thẳng điều này thay vì coi A1 là cải thiện mô hình.
- **F2 hầu như không phân biệt các mô hình chính** (0,598–0,604), nên AP và AUC mới là chỉ số phân biệt. Cả năm đều vượt xa mốc "đoán tất cả là bệnh" (0,447).
- Với B1, B2, B3 và stacking, ngưỡng 0,5 cho recall rất thấp (0,10–0,16) vì xác suất không được cân bằng; chọn ngưỡng trên VAL là bắt buộc.
- Decision Tree có AUC 0,600, xác suất rời rạc theo lá, nên hai ngưỡng cho kết quả giống nhau. Đây chỉ là đối chứng cây đơn để thấy lợi ích của ensemble, không phải ứng viên.
- Dummy ở ngưỡng F2 đoán tất cả là bệnh (ngưỡng 0,01): recall = 1, precision = 0,139.
- AP và AUC không đổi giữa hai ngưỡng của cùng một mô hình, đúng với tính chất của chỉ số.

**Kết quả TEST:** không thuộc pipeline B (test của B bị khóa). Held-out, confusion matrix, đường PR/ROC và bootstrap 5 cặp được chạy một lần ở A4/A5 sau khi nhóm mở FINAL release.

## 4b. Ba kịch bản cải tiến A1–A3 (đề cương §4.4)

| Mã | Cấu hình | Số chính (VAL/CV, chưa có test) | Kết luận |
|---|---|---|---|
| **B3** | XGBoost, không trọng số (mốc) | CV-AP 0,4365, recall bệnh 0,167 ở ngưỡng 0,5 | Mô hình ứng viên; bắt khoảng 17% ca bệnh ở ngưỡng 0,5 |
| **A1** | B3 + trọng số lớp | CV-AP 0,4360, recall bệnh 0,795 ở ngưỡng 0,5 | Nâng recall ở ngưỡng 0,5, AP không đổi |
| **A2** | A1 + ngưỡng F2 trên VAL (khóa 0,4604) | VAL F2 0,5998 → 0,6039 | Cải thiện nhỏ ở F2 so với ngưỡng 0,5 của A1; **so với B3 + ngưỡng F2 (0,6033) không có lợi thêm** |
| **A3** | A2 + 10 đặc trưng (B4) | VAL AP 0,4226, F2 0,6010 (so với 21 biến: 0,4256 / 0,6039) | Giảm nhỏ; chi tiết ở báo cáo B4 |

## 5. Ý nghĩa thống kê (paired bootstrap)

**Thuộc A5 (held-out).** Protocol V4 khai báo 5 cặp bootstrap, 1.000 lần, chỉ chạy trên held-out sau khi nhóm mở FINAL release; pipeline B không chạy bootstrap.

## 6. Nghiệm mở rộng phụ – bài 3 lớp

| Strategy | AP lớp "tiểu đường" ± sd | F1-macro |
|---|---:|---:|
| none | **0,4347** ± 0,0021 | 0,4005 |
| class_weight | 0,4125 ± 0,0033 | **0,4207** |

Chạy trên **TRAIN chính (177.576 dòng)**, không dùng validation/test; chỉ chạy khi file 3 lớp thẳng hàng với file nhị phân theo S9: 21 cột đặc trưng trùng tên/thứ tự/giá trị từng dòng **và** `Diabetes_012 == 2 ⇔ Diabetes_binary == 1` (`aux_3class_alignment.json`: aligned = true; tiền đái tháo đường → nhị phân 0). SMOTE và ADASYN không chạy trên bài 3 lớp vì lớp tiền tiểu đường chỉ chiếm khoảng 1,8%. `class_weight` nâng F1-macro nhưng giảm AP lớp dương, đây là đánh đổi điển hình. Nghiệm phụ này củng cố quyết định lấy bài 2 lớp làm bài chính và **không nằm trong pipeline chính** (Protocol V4).

## 6b. Biểu đồ

| Hình | Nội dung | Trạng thái |
|---|---|---|
| `b2b3_ap_by_strategy.png` | AP theo 5 chiến lược mất cân bằng × mô hình | có |
| `b2b3_recall_vs_ap.png` | Đánh đổi recall lớp bệnh ↔ AP của XGBoost | có |
| `b2b3_ablation_preprocessing.png` | CV-AP ± sd của 3 cấu hình tiền xử lý | có |
| `b2b3_aux_3class.png` | Kết quả nghiệm phụ 3 lớp | có |
| `b2b3_group_split_sensitivity.png` | So sánh split stratified và split theo nhóm vector (TRAIN) | có |
| `b2b3_bootstrap_ci.png`, `b2b3_final_test_metrics.png`, `b2b3_confusion_primary.png`, `b2b3_precision_recall_curve.png`, `b2b3_roc_curve.png`, `b2b3_subgroup_age_sex.png` | Cần kết quả held-out | không thuộc pipeline B (A5) |

## 6c. Đánh giá bổ sung theo đề cương

**Độ nhạy với trùng lặp (đề cương §4.1).** Vì giữ đủ dòng nên các vector giống hệt có thể rơi vào cả train và validation của một split ngẫu nhiên. Để kiểm tra, so CV stratified với GroupKFold theo nhóm vector trùng (cùng XGBoost + class_weight, 3 fold, **chỉ trên tập train**, không chạm val/test):

| Split | CV-AP | sd | Số nhóm |
|---|---:|---:|---:|
| Stratified (mặc định) | 0,4360 | 0,0035 | 162.300 |
| GroupKFold theo nhóm vector trùng | 0,4350 | 0,0038 | 162.300 |

Chênh lệch −0,0010, nhỏ hơn độ lệch chuẩn; nhóm lớn nhất có 42 dòng (nhật ký chạy). **Không thấy dấu hiệu kết quả lạc quan do bản sao.** Không gọi đây là chia theo bệnh nhân vì file không có mã định danh người tham gia.

**Phân tích theo nhóm tuổi và giới (đề cương §4.6):** thuộc A5 (cần held-out); pipeline B không thực hiện.

**Chuẩn hóa biến (đề cương §4.2).** Logistic Regression chạy trong `Pipeline([StandardScaler, LogisticRegression])`; mô hình cây không chuẩn hóa.

**Mã băm dữ liệu (đề cương §3.1).** `diabetes_binary_health_indicators_BRFSS2015.csv`, 22.738.154 byte, **SHA-256 toàn file = `19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0`** (khớp bản chuẩn của nhóm; lưu trong `locked_config.json` cùng `idx_sha256` của split).

## 7. Thảo luận (tạm thời, trước test)

**Điểm mạnh:** pipeline tái lập được (seed, chỉ số split, phiên bản thư viện, mã băm dữ liệu); quy trình dev/test tách bạch; ngưỡng khóa ở dev sẽ được kiểm tra tái lập ở bước test (cảnh báo nếu lệch).

**Hạn chế (nêu thẳng):**
1. `class_weight` phần lớn chỉ dịch ngưỡng (§4): lợi ích của A1 so với B3 sau khi chọn ngưỡng F2 là không đáng kể.
2. Lưới XGBoost chạm biên nhỏ nhất ở hai tham số (§3) và nhóm **quyết định không mở rộng lưới**, nên siêu tham số có thể chưa tối ưu; đề cương giới hạn 10–15 cấu hình mỗi họ (lưới hiện có 12).
3. Logistic và Decision Tree **dùng tham số mặc định theo quyết định của nhóm** (không tune), nên khoảng cách AP với XGBoost có thể bị phóng đại; Logistic chỉ có StandardScaler, Decision Tree không giới hạn độ sâu. Mọi so sánh với B1 và B1b cần đọc kèm giới hạn này.
4. AUC trên VAL khoảng 0,828, chưa đạt mục tiêu nội bộ 0,85 đặt từ trước; F1-macro 0,610–0,626 cũng dưới mục tiêu 0,75, và mục tiêu F1-macro nên xem lại vì nhóm đã chọn F2. Nguyên nhân khả dĩ: nhiễu nhãn của dữ liệu tự báo cáo (còn 1.566 nhóm vector có nhãn mâu thuẫn, nên có trần hiệu năng) và lớp bệnh chỉ chiếm 13,9%.
5. Stacking với `class_weight` không cân bằng được recall ở ngưỡng 0,5 (xem §3 (v)); chưa thử sửa vì stacking không vượt XGBoost đơn trên VAL.
6. Một seed, một split; khoảng tin cậy bootstrap (sau test) chỉ phản ánh bất định lấy mẫu test.
7. Dữ liệu tự báo cáo, cắt ngang, một năm khảo sát; không suy rộng sang người Việt Nam và không diễn giải là nguy cơ mắc bệnh tương lai.

**Hướng phát triển:** (a) hiệu chỉnh xác suất (Platt/isotonic); (b) tune Logistic và Decision Tree cùng ngân sách (nhóm chưa làm); (c) mở rộng lưới XGBoost về phía giá trị nhỏ hơn (nhóm chưa làm); (d) kết hợp SHAP với permutation importance của B4.

## 8b. Quyết định của nhóm về baseline và lưới tune

**Đã chốt (phương án A):** **không tune Logistic và Decision Tree; không mở rộng lưới XGBoost.** Cấu hình được khóa như sau:

| Mô hình | Siêu tham số | Ghi chú |
|---|---|---|
| XGBoost (B3/A1) | Tune GridSearch 3-fold, không trọng số, 12 cấu hình | n_estimators=150, lr=0,1, max_depth=4 (hai tham số ở biên nhỏ nhất của lưới) |
| Random Forest (B2) | Tune GridSearch 3-fold (n_estimators, max_depth), không trọng số | n_estimators=300, max_depth=12 |
| Logistic (B1) | **Mặc định** (C=1,0) + StandardScaler | Không trọng số, không tune |
| Decision Tree (B1b) | **Mặc định** (không giới hạn độ sâu) | Không trọng số, không tune |
| Stacking (A1) | XGBoost đã tune, nhưng RF cơ sở **200 cây, mặc định** | Không khớp RF đã tune (300 cây, max_depth=12) |

**Hệ quả cần ghi vào báo cáo cuối:** (1) so sánh XGBoost với Logistic và Decision Tree không cùng ngân sách tune, trái với tinh thần đề cương §4.3, nên ΔAP so với hai mô hình này có thể bị phóng đại; (2) XGBoost chỉ được tune trên lưới 12 cấu hình có hai tham số ở biên, nên có thể chưa tối ưu. Hai điểm này là giới hạn của nghiên cứu, không phải kết quả.

**Cập nhật theo Protocol V4 (đề xuất, chờ nhóm duyệt):** baseline chính thức B0–B2 và B3 do A4 tune trên lưới có thứ tự (Logistic 10 giá trị C, Random Forest 10 cấu hình, XGBoost 12 cấu hình). Lưới XGBoost 12 cấu hình của B trùng lưới V4; kết quả A4 DEV: B2 và B3 trùng B (AP validation 0,4231 và 0,4258), B1 (A4, đã tune) 0,4042 so với 0,4039 của B (mặc định). Vì vậy so sánh XGBoost–Logistic/Decision Tree ở pipeline B vẫn mang giới hạn «không cùng ngân sách tune»; số chính thức lấy từ A4.

## 8. Tái lập

```
# Môi trường: requirements.txt = bản ghim trùng lock A4 V4 (+ imbalanced-learn). Kết quả 28/11 chạy trên Kaggle mặc định, KHÔNG phải bản ghim này.
pip install -r requirements.txt

# Kaggle: Notebook -> Add Input -> dataset "diabetes-health-indicators-dataset"; dán nguyên file (runlog đã nhúng sẵn)
B_PHASE=dev python code/b2_b3_pipeline.py   # ≈ 28 phút (CPU) -> locked_config.json, val_metrics.csv, run_log_dev.txt
# Pha test của B bị khóa (B_ALLOW_TEST=1 chỉ dùng cho smoke test dữ liệu giả); held-out chạy ở A4/A5.
python code/make_report_figures.py            # chạy từ thư mục gốc repo

# Đối chiếu dev (28/11): XGBoost + class_weight CV-AP 0,4360; VAL AP 0,4256, AUC 0,828, ngưỡng F2 khóa 0,4604
```
