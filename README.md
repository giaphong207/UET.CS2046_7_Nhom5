# AI Midterm – Research Track | Nhóm 05 – Thành viên C

**Đinh Gia Phong – C** | UET.CS2046_7 | BRFSS 2015

Nghiên cứu phân loại trạng thái nhãn đái tháo đường từ các chỉ báo sức khỏe, khảo sát mất cân bằng lớp và khả năng giải thích mô hình. Branch này tập trung vào baseline, đối chứng, phân tích độ nhạy, kiểm toán nhãn, tổng hợp kết quả và tài liệu nghiên cứu do C phụ trách. Đây không phải toàn bộ pipeline tích hợp của nhóm.

## 1. Phạm vi

- B0 Dummy, B1 Logistic Regression, B2 Random Forest; Decision Tree bổ sung.
- X1–X5: Gaussian NB, MLP, Linear SVM hiệu chỉnh sigmoid, LR + SMOTE, RF + SMOTE (tái triển khai có điều chỉnh theo Xie et al., 2019).
- S4: kiểm thử tương thích và RunGuard trên synthetic; S7: Group-vector CV trên train; S8: Bootstrap/visualization synthetic; S9: kiểm toán nhãn; S9.5: tổng hợp kết quả lịch sử B/C.
- Tổng hợp SP2, tài liệu tham khảo IEEE/Zotero. A phụ trách A4/A5 và XAI; B phụ trách dữ liệu/pipeline tích hợp; D phụ trách QA nghiệm thu và SP3.

## 2. Dữ liệu và phương pháp

Nguồn: [Diabetes Health Indicators Dataset](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset), BRFSS 2015.

- CSV chính: `diabetes_binary_health_indicators_BRFSS2015.csv`, 253.680 dòng, 21 đặc trưng; 35.346 nhãn dương (13,93%).
- Nhãn dương tương ứng `Diabetes_012 == 2`; 4.631 dòng tiền đái tháo đường thuộc lớp âm. Không sửa nhãn, không dedup trong pipeline chính.
- SHA-256 CSV: `19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0`.
- Shared split của B: 177.576/38.052/38.052, seed 42; Stratified 3-fold CV trên train; AP là chỉ số chính.
- Max F2 trên validation, lưới 199 ngưỡng từ 0,01 đến 0,99, hòa chọn nhỏ nhất; F1 là phân tích độ nhạy.
- Nhánh C chỉ báo cáo CV/validation trên dữ liệu thật; không có lượt đánh giá holdout thật do C thực hiện. S9 đối chiếu nhãn trên toàn dữ liệu, không đánh giá mô hình.

## 3. Cấu trúc

| Đường dẫn | Nội dung |
|---|---|
| `code/` | 6 script C |
| `notebooks/` | Notebook baseline/Xie/S4, S7, S8, S9, S9.5 |
| `notebooks/legacy/` | Notebook V1/V2 lịch sử, không thuộc pipeline V4 |
| `report/results/C_baseline/` | B0–B2, DT, tuning, F1/F2 và log |
| `report/results/C_xie/` | X1–X5 và tuning |
| `report/results/C_group_cv/` | Kết quả và hình S7 |
| `report/results/C_aggregate/` | 27 đầu ra S9.5 |
| `report/QA/` | Minh chứng kiểm thử phần việc C; không phải biên bản QA toàn nhóm |
| `docs/` | Hướng dẫn và hồ sơ bàn giao |
| `docs/references/` | Zotero CSL JSON và IEEE Bibliography |

## 4. Kết quả chính của C

| Mô hình | AP validation | ROC-AUC | F2 (Max F2) |
|---|---:|---:|---:|
| B0 Dummy | 0,1393 | 0,5000 | 0,4474 |
| B1 Logistic | 0,4042 | 0,8207 | 0,5983 |
| B2 Random Forest | 0,4231 | 0,8238 | 0,5978 |
| Decision Tree | 0,3956 | 0,8135 | 0,5869 |
| X1 Gaussian NB | 0,3491 | 0,7895 | 0,5797 |
| X2 MLP | 0,4261 | 0,8274 | 0,6028 |
| X3 Linear SVM | 0,4029 | 0,8208 | 0,6011 |
| X4 LR + SMOTE | 0,4013 | 0,8194 | 0,5971 |
| X5 RF + SMOTE | 0,4042 | 0,8168 | 0,5955 |

Nguồn: CSV trong `report/results/C_baseline/` và `C_xie/`. Giá trị làm tròn theo nguồn. X2/DT/X1–X5 không thuộc pool FINAL V4. Kết quả A4 DEV là nguồn chính cho báo cáo chung; AP baseline A/C trùng ở độ chính xác 4 chữ số đã báo cáo, không chứng minh score giống từng phần tử.

S7: GroupKFold giảm số bản ghi đánh giá có vector trùng phần fit từ 19.078 xuống 0 trong train-CV. AP LR 0,407068 → 0,407090; RF 0,430360 → 0,430687. Không suy ra tương đương thống kê.

S4: 17/17 kiểm thử synthetic; S8: 25/25 synthetic; S9: 0 sai khác với ánh xạ diabetes-only; S9.5: 10/10 QA, 27/27 đầu ra byte-identical trong môi trường đã kiểm thử.

## 5. Hướng dẫn sử dụng

Đọc [hướng dẫn tái lập](docs/C_REPRODUCIBILITY.md) trước khi chạy. S4 phụ thuộc snapshot B v15 đã kiểm thử và shared split tương ứng. `requirements_C_S4.txt` ghi các phiên bản quan sát được, không phải full lock hoặc cam kết cài đặt trên mọi nền tảng.

**Không mở thêm holdout hiện tại, không refit hoặc chọn lại model/threshold từ kết quả holdout.** Chỉ chạy synthetic, tái lập DEV train/validation khi cần thiết, hoặc hậu kiểm kết quả lưu. Dùng thư mục output mới, không ghi đè artifact gốc.

## 6. Trạng thái và tài liệu

Protocol V4 đã thống nhất về nội dung khoa học. A4 DEV khóa FINAL = B3 và REDUCED = A3-10; A5 ngày 06/12/2026 là đánh giá nội bộ exploratory, chưa được reviewer phê duyệt độc lập. Nhánh C không chứa đầy đủ artifact A/B/D. SP2 đang được D review; bản chính thức và commit tích hợp được nhóm xác nhận khi bàn giao.

- [Đóng góp cá nhân](docs/C_CONTRIBUTIONS.md)
- [Danh mục minh chứng](docs/C_ARTIFACT_INDEX.md)
- [Hướng dẫn tái lập](docs/C_REPRODUCIBILITY.md)
- [Lịch sử và trạng thái cập nhật](docs/C_CHANGELOG.md)
- [Giới hạn](docs/C_KNOWN_LIMITATIONS.md)
- [Cập nhật hướng dẫn baseline](report/results/C_baseline/README_CURRENT.md)

Các README/manifest lịch sử được giữ nguyên để truy vết; nếu trạng thái cũ khác với bản hiện hành, ưu tiên tài liệu cập nhật có ghi phạm vi và thời điểm. Không chỉnh sửa hồi tố các kết quả.

## 7. Tài liệu tham khảo

Xie et al. (2019), DOI: [10.5888/pcd16.190109](https://doi.org/10.5888/pcd16.190109); Saito & Rehmsmeier (2015), DOI: [10.1371/journal.pone.0118432](https://doi.org/10.1371/journal.pone.0118432). Danh mục đầy đủ xem `docs/references/` và SP2.
