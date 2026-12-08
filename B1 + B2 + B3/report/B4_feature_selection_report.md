> **Đã cập nhật theo DEV 28/11 (mã `2026-11-25.3`).** Toàn bộ CSV của B4 **giống hệt** bản 22/11 (max|Δ| = 0), nên số liệu bên dưới không đổi; bản cũ lưu ở `report/results/_archive_code_2026-11-22/`.

# B4 – Chọn lọc đặc trưng (Feature Selection): Diabetes BRFSS 2015

**Phụ trách:** Thành viên B (Data & Pipeline) — kết quả dùng cho phần SHAP/XAI của A
**Trạng thái:** bước **DEV đã chạy lại 28/11** (CV trên train và đánh giá trên validation, mã `2026-11-25.3`, mô hình = **XGBoost**); **pha TEST của pipeline B bị khóa** — held-out chỉ đánh giá ở A4/A5 (FINAL release đang PENDING). Ghi chú: `rfe_xgb` cho kết quả trùng `xgb_gain` ở mọi k nên **không phải RFE thật**; Protocol V4 đề xuất loại bỏ.
**Môi trường (lần chạy 28/11):** Kaggle Notebook (CPU), ảnh Kaggle mặc định (Python 3.13, xgboost 3.4.1; không dùng bản ghim), seed = 42, XGBoost (`tree_method=hist`), N_FOLDS = 3; bước dev chạy 241 giây
**Tham số mô hình:** lấy từ `locked_config.json` của B2/B3 — XGBoost `n_estimators=150, learning_rate=0,10, max_depth=4`, chiến lược `class_weight` (tức A1)
**Cơ sở học thuật:** `report/SP1_survey_report.md` §2.6 + `report/references.bib`
**Mã nguồn:** `code/b4_feature_selection.py` · Số liệu: `report/results/B4/` · Hình: `report/figures/B4/` · Nhật ký: `report/results/B4/run_log_dev.txt`

## 1. Thiết kế

- **Cùng dữ liệu và split với B2/B3:** giữ đủ 253.680 dòng; đọc `report/results/B2_B3/idx_*.npy` (177.576 / 38.052 / 38.052). Code dừng với thông báo lỗi nếu kích thước chỉ số không khớp dữ liệu.
- **Selector fit bên trong từng fold CV trên train** (không rò rỉ); bước chọn tập cuối fit trên toàn train.
- **Tái lập:** bước dev B4 đã chạy hai lần trên hai phiên Kaggle khác nhau và cho kết quả giống hệt (tập đã chọn, CV, VAL, permutation importance).
- **Hai bước dev/test** như B2/B3: dev chọn tập đặc trưng và ngưỡng F2 trên VAL, ghi `b4_locked_config.json`; test chạy một lần.
- **6 phương pháp × k ∈ {21, 15, 10, 5}** (đề cương §2.2 yêu cầu so 21 biến với 15, 10, 5 biến).

| Nhóm | Phương pháp | Cách hoạt động |
|---|---|---|
| đối chứng | baseline | giữ đủ 21 đặc trưng |
| filter | variance | loại biến phương sai 0, giữ k biến có phương sai lớn nhất |
| filter | corr_dedup | loại biến có \|r\| ≥ 0,95 với biến đứng trước, rồi lấy top-k theo phương sai |
| filter | mutual_info | top-k theo thông tin tương hỗ với nhãn |
| filter | anova_f | top-k theo F-test ANOVA |
| embedded | xgb_gain | top-k theo gain importance của XGBoost |
| wrapper | rfe_xgb | ⚠ trong code chỉ xếp hạng một lần theo gain, **không loại dần** nên không phải RFE thực sự; kết quả trùng hoàn toàn với xgb_gain (xem §7) |

## 2. Kết quả CV (AP trung bình, 3-fold stratified trên train, chiến lược class_weight)

| Phương pháp | k = 15 | k = 10 | k = 5 |
|---|---|---|---|
| baseline (đủ 21 biến) | 0,4360 | | |
| variance | 0,4280 | 0,4136 | 0,3530 |
| corr_dedup | 0,4280 | 0,4136 | 0,3530 |
| mutual_info | 0,4296 | 0,4226 | 0,4017 |
| anova_f | 0,4309 | 0,4282 | 0,4056 |
| xgb_gain | 0,4352 | **0,4316** | 0,3673 |
| rfe_xgb | 0,4352 | 0,4316 | 0,3673 |

Ở k = 21 mọi phương pháp giữ đủ 21 biến nên chỉ có một dòng (baseline). Độ lệch chuẩn qua fold khoảng 0,003–0,007 (`b4_feature_selection_cv.csv`).

Ngưỡng dung sai: 0,4360 − 0,01 = 0,4260. Ở k = 15 mọi phương pháp đều vượt ngưỡng. Ở k = 10 có **anova_f, xgb_gain, rfe_xgb** vượt ngưỡng; ở k = 5 không phương pháp nào vượt ngưỡng.

## 3. Tập được chọn theo quy tắc

**Quy tắc (đề cương §2.2):** lấy AP của 21 biến làm chuẩn, giữ các cấu hình có `cv_AP ≥ chuẩn − 0,01`, chọn tập **nhỏ nhất**; tie-break theo F1-macro (≥ max − 0,01) như ghi trong `b4_selected_config.csv`.

> **Lệch so với đề cương:** đề cương §2.2 yêu cầu kiểm tra "trên validation", nhưng quy tắc chọn dựa trên CV trên train (để không dùng validation hai lần). Đối chiếu lại trên VAL (§4) cho cùng kết luận: tập đã chọn giảm AP 0,0030 so với 21 biến, trong dung sai 0,01.

**Kết quả:** `xgb_gain`, **k = 10** (CV-AP 0,4316, ΔCV-AP = −0,0044 so với 21 biến).

- **Giữ lại (10):** HighBP, GenHlth, HighChol, DiffWalk, Age, HeartDiseaseorAttack, BMI, CholCheck, HvyAlcoholConsump, Sex.
- **Loại (11):** Smoker, Stroke, PhysActivity, Fruits, Veggies, AnyHealthcare, NoDocbcCost, MentHlth, PhysHlth, Education, Income.
- **Tập 15 biến (xgb_gain)** gồm 10 biến trên cùng thêm Income, Stroke, Education, MentHlth, PhysHlth (`b4_k15_features.csv`).

Lần này biến Sex được **giữ lại** trong tập 10 biến. Biên so với ngưỡng dung sai là 0,0056, lớn hơn độ lệch chuẩn CV (0,0041) khoảng 1,4 lần, nhưng ở k = 10 còn một phương pháp khác (anova_f, 0,4282) cũng đạt dung sai; việc chọn xgb_gain là do AP cao hơn.

## 4. Kết quả trên VALIDATION (fit trên train, chưa chạm test)

| Bộ đặc trưng | Ngưỡng | AP | AUC | Recall | Precision | F2 | F1-macro | MCC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 21 (đủ bộ) | F2 (VAL) 0,4604 | 0,4256 | 0,828 | 0,829 | 0,290 | 0,604 | 0,610 | 0,353 |
|  | 0,5 | 0,4256 | 0,828 | 0,792 | 0,304 | 0,600 | 0,626 | 0,359 |
| 10 (xgb_gain, đã chọn) | F2 (VAL) 0,4505 | 0,4226 | 0,826 | 0,836 | 0,283 | 0,601 | 0,602 | 0,347 |
|  | 0,5 | 0,4226 | 0,826 | 0,795 | 0,300 | 0,598 | 0,622 | 0,355 |
| 15 (xgb_gain) | F2 (VAL) 0,4604 | 0,4258 | 0,828 | 0,827 | 0,290 | 0,603 | 0,610 | 0,353 |
|  | 0,5 | 0,4258 | 0,828 | 0,791 | 0,304 | 0,599 | 0,626 | 0,359 |

- Dòng "21 (đủ bộ)" trùng với A1 của B2/B3 (AP 0,4256, AUC 0,828, ngưỡng 0,4604), xác nhận hai pipeline khớp nhau.
- Rút gọn xuống 10 biến làm AP giảm 0,0030, AUC giảm 0,0022, F2 (tại ngưỡng VAL) giảm 0,0029.
- Tập 15 biến gần như **không mất gì** trên VAL (AP 0,4258 so với 0,4256).
- Các chênh lệch này nhỏ so với độ lệch chuẩn CV (≈ 0,004); kết luận thống kê chờ bootstrap trên test.

**Kết quả TEST và bootstrap:** không thuộc pipeline B. Rút gọn đặc trưng trong V4 (A3-15/10/5) được đánh giá ở A4 DEV: A3-10 có AP validation 0,4222 (giảm 0,0026 so với A2 0,4248), được chọn làm REDUCED; held-out và bootstrap (cặp REDUCED − A2) chạy ở A5 sau khi nhóm mở FINAL release.

## 5. Permutation importance (10 đặc trưng đã chọn, tập validation, 15 lần lặp, scoring = AP)

| # | Đặc trưng | Giảm AP trung bình | Độ lệch chuẩn |
|---:|---|---:|---:|
| 1 | BMI | 0,0798 | 0,0034 |
| 2 | GenHlth | 0,0764 | 0,0025 |
| 3 | Age | 0,0367 | 0,0016 |
| 4 | HighBP | 0,0289 | 0,0024 |
| 5 | HighChol | 0,0265 | 0,0025 |
| 6 | HvyAlcoholConsump | 0,0068 | 0,0011 |
| 7 | HeartDiseaseorAttack | 0,0055 | 0,0010 |
| 8 | DiffWalk | 0,0052 | 0,0006 |
| 9 | CholCheck | 0,0046 | 0,0007 |
| 10 | Sex | 0,0039 | 0,0006 |

Năm đặc trưng đầu (BMI, GenHlth, Age, HighBP, HighChol) chiếm phần lớn độ quan trọng; năm đặc trưng sau đóng góp nhỏ nhưng dương (≥ 0,0039, lớn hơn độ lệch chuẩn của chúng). Bảng chỉ tính trên 10 biến đã chọn, nên không kết luận được về 11 biến bị loại. Đây là diễn giải về đóng góp vào dự đoán, không phải tác động nhân quả; dùng làm bộ khung để A đối chiếu với SHAP.

## 6. Kết luận tạm thời (trước test)

Theo tiêu chí đặt trước của đề cương (giảm AP ≤ 0,01), tập 10 biến đạt yêu cầu trên cả CV và VAL; tập 15 biến gần như không mất AP. Có hai phương án trình bày: (i) báo cáo tập 10 biến là kết quả của quy tắc đặt trước; (ii) báo cáo tập 15 biến là tập gọn "không thấy mất mát". **Khuyến nghị:** giữ mô hình 21 biến làm mô hình chính (SHAP, phân tích nhóm), báo cáo hai tập rút gọn như ablation A3 với số liệu test sau khi chạy; kết luận về ý nghĩa thống kê chờ bootstrap.

## 7. Thảo luận

- **Ưu điểm:** selector fit trong fold (không rò rỉ); cùng split với B2/B3 nên so sánh trực tiếp; dòng 21 biến khớp A1 của B2/B3; permutation importance trên validation là kiểm chứng độc lập cho SHAP; danh sách tập 15 biến được lưu để trích dẫn.
- **Hạn chế:**
  1. Quy tắc chọn dựa trên CV trên train, không phải trên validation như đề cương §2.2 (xem §3); đã đối chiếu trên VAL.
  2. `rfe_xgb` không phải RFE thực sự và cho kết quả trùng với `xgb_gain`. Cần sửa code nếu muốn so sánh RFE đúng nghĩa.
  3. Các chênh lệch giữa phương pháp/k nhỏ so với độ lệch chuẩn CV, nên việc chọn đúng một phương pháp ở k = 10 có phần may rủi.
  4. Việc tập 10 biến gồm HvyAlcoholConsump và CholCheck chỉ là liên hệ thống kê trong dữ liệu khảo sát; không diễn giải nhân quả.
  5. Một seed, một split; bootstrap (sau test) chỉ phản ánh bất định lấy mẫu test.
- **Hướng phát triển:** (a) sửa `rfe_xgb` thành RFE thật; (b) kết hợp với SHAP để xác định tập tối thiểu giữ AUC; (c) so sánh với tập chọn theo SHAP.

## 8. Tái lập

```
pip install -r requirements.txt   # bản ghim trùng lock A4 V4 (+ imbalanced-learn); kết quả 28/11 chạy trên Kaggle mặc định
# Chạy SAU b2_b3_pipeline.py dev (cần idx_*.npy và locked_config.json của B2/B3)
B_PHASE=dev python code/b4_feature_selection.py   # ≈ 4 phút -> b4_locked_config.json, run_log_dev.txt
# Pha test của B bị khóa; held-out chạy ở A4/A5.
```

Đối chiếu dev: bộ 21 biến có VAL AP / AUC = 0,4256 / 0,828; bộ 10 biến = 0,4226 / 0,826.
