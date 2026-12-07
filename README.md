# Phân loại Nguy cơ Đái tháo đường trên Dữ liệu Khảo sát Sức khỏe BRFSS 2015

**Học phần:** Trí tuệ nhân tạo (`UET.CS2046_7`) – **Nhóm 5** (Research Track)

> **[Tuyên bố Giới hạn Diễn giải]**  
> Nghiên cứu này chỉ thực hiện phân loại trạng thái khảo sát sức khỏe tại thời điểm thu thập dữ liệu phân loại trạng thái đái tháo đường (nhãn 1) so với không đái tháo đường (nhãn 0, gồm cả tiền đái tháo đường). Mô hình **tuyệt đối không** dự báo thời điểm mắc bệnh trong tương lai, **không** suy luận quan hệ nhân quả y học và **không** thay thế chẩn đoán lâm sàng.

---

## 1. Cấu trúc Thư mục Dự án

```text
UET.CS2046_7_Nhom5/
├── data/               # Chứa dữ liệu gốc & file lưu chỉ số chia tập (bị chặn bởi .gitignore)
├── notebooks/          # Chứa notebook khám phá dữ liệu (EDA) và kịch bản kiểm thử (QA)
├── src/                # [CHỜ GỘP] mã pipeline chính; hiện nằm ở gói của A và B, chưa có trên nhánh này
├── qa/                 # Công cụ kiểm độc lập của D (xem mục 5)
├── docs/               # Chứa tài liệu khảo sát, bài báo nền và báo cáo tổng hợp (SP1, SP2)
├── .gitignore          # Quy tắc chặn đẩy dữ liệu nặng (*.csv) lên GitHub
├── requirements.txt    # [CHỜ GỘP] hiện chưa có; môi trường chính thức là khóa 48 gói (SHA 6864913e…)
└── README.md           # Tài liệu hướng dẫn tái lập kết quả
```

---

## 2. Dữ liệu & Kiểm chứng

1. **Tải dữ liệu:** Tải bộ dữ liệu *Diabetes Health Indicators Dataset (BRFSS 2015)* trên Kaggle, sử dụng file `diabetes_binary_health_indicators_BRFSS2015.csv` (253.680 bản ghi, 21 đặc trưng, 1 biến mục tiêu `Diabetes_binary`).
2. **Vị trí lưu:** Đặt file CSV vào thư mục `data/` ở thư mục gốc dự án.
3. **Mã kiểm chứng (Checksum):**
   * **Tên file:** `diabetes_binary_health_indicators_BRFSS2015.csv`
   * **SHA-256:** `19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0`

---

## 3. Cài đặt Môi trường (Python 3.10+)

```bash
python -m venv venv
source venv/bin/activate      # Linux/macOS
venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

---

## 4. Quy tắc Thực nghiệm & Chống Rò rỉ Dữ liệu

* **Tính tái lập:** Cố định `random_state = 42` cho toàn bộ quá trình chia tập, huấn luyện, tối ưu siêu tham số và kiểm định Bootstrap.
* **Toàn vẹn dữ liệu:** Giữ nguyên toàn bộ **253.680 bản ghi**; **tuyệt đối không xóa** 24.206 dòng trùng toàn bộ (trùng cả 22 cột) bằng `drop_duplicates()`. Không nhầm với "25.772 bản sao" trong báo cáo của B, là số bản có vector đặc trưng trùng nhau (không xét nhãn).
* **Chia tập:** Stratified Split theo tỷ lệ **70% Train – 15% Validation – 15% Test** (3-fold Stratified CV trên Train) và lưu file chỉ số chia tập dùng chung.
* **Chống rò rỉ (Data Leakage):** Mọi bước tiền xử lý, chọn lọc đặc trưng hoặc lấy mẫu lại chỉ thực hiện bên trong từng fold của Train; giữ nguyên phân bố gốc của Validation và Test.
* **Tiêu chí đánh giá:**
  * Dùng **Average Precision (AP)** để chọn mô hình tốt nhất trên Validation.
  * Tối ưu ngưỡng quyết định theo **F2-score** trên Validation (đối chiếu với ngưỡng `0.5`, báo cáo kèm Precision, Recall, Specificity, ROC-AUC).
  * Tập **Test** chỉ dùng để báo cáo sau khi đã khóa cấu hình, không dùng để chọn lại mô hình, ngưỡng hay biến. **Test không còn "chưa từng nhìn"**: xem mục "Tình trạng tập Test" bên dưới.

### Tình trạng tập Test

* Gói Kaggle cũ của B (LightGBM) đã tính chỉ số và bootstrap trên đúng 38.052 chỉ số test này, trước lượt của A.
* Ngày 06/12/2026 A chạy một lượt test **exploratory** (run `m5_20261206T151904191668Z_4165fb65493b`, phạm vi `EXPLORATORY_NOT_INDEPENDENTLY_APPROVED`). Quyền chạy do D cho bằng lời; file reviewer vẫn **PENDING**, không ký lùi ngày.
* Vì vậy mọi số test và phân tích theo nhóm (giới, tuổi) là **mô tả sau khi test đã lộ**, không phải ước lượng độc lập.

---

## 5. Hướng dẫn Tái lập Kết quả (How to Reproduce)

> **[CHỜ GỘP]** Các lệnh dưới là kế hoạch ban đầu; các file `src/*.py` chưa có trên nhánh này. Cập nhật đường dẫn thật khi B gộp mã vào `main`.

```bash
# Bước 1: Kiểm tra tính toàn vẹn dữ liệu & xuất chỉ số chia tập 70-15-15
python src/split_data.py

# Bước 2: Huấn luyện các mô hình cơ sở (Baseline: E0 – E3)
python src/train_baselines.py

# Bước 3: Huấn luyện mô hình cải tiến & thực nghiệm Ablation (E4 – E10)
python src/train_models.py

# Bước 4: Đánh giá Test, kiểm định Paired Bootstrap (1.000 lần) & giải thích SHAP
python src/evaluate_test.py
```
## 5b. Công cụ QA (thư mục `qa/`)

| File | Vai trò |
|---|---|
| `qa_label_check.py` | Đối chiếu 2 CSV (2 lớp và 3 lớp) để xác minh nghĩa nhãn. Kết quả thật: lớp 0 = 213.703, lớp 1 (tiền ĐTĐ) = 4.631 đều ra nhãn 0, lớp 2 (ĐTĐ) = 35.346 ra nhãn 1 |
| `qa_baseline.py` | Kiểm dữ liệu, split và đối chiếu số baseline B0–B2 của B và C |
| `qa_a_dev.py` | Kiểm độc lập thư mục kết quả A4 V4 DEV (chỉ train và validation) |
| `qa_a_run.py` | Kiểm đầu ra A4/A5 bản V3. **Không dùng cho DEV V4**; giữ lại cho giai đoạn FINAL nếu có |
| `posthoc/subgroup_from_saved_predictions.py` | Phân tích lỗi theo giới và tuổi từ dự đoán đã lưu của lượt test 06/12 (mô tả sau khi test đã lộ). Kết quả: `posthoc/subgroup_sex_age_posthoc.csv`. Không đưa predictions vào git |
| `make_synthetic_brfss.py` | Tạo CSV giả cùng schema để diễn tập, không dùng để báo cáo |
| `test_*.py` | 51 test trên dữ liệu tổng hợp: `python -m pytest qa -q` |

### Chạy kiểm A4 V4 DEV

```bash
python qa/qa_a_dev.py --dev-dir <thu_muc_ket_qua_DEV> \
  --data data/diabetes_binary_health_indicators_BRFSS2015.csv \
  --ref-split-npz shared_split_indices.npz \
  --protocol <protocol_v4.json> --lock requirements-lock.txt \
  --approval A4_DEV_AUTHORIZATION.json --author "<tên tác giả code>" \
  --manifest-sha <SHA256 manifest do người kiểm độc lập ghi> --official
```

Thoát với mã 1 nếu có mục FAIL.

### Giới hạn (đọc trước khi dùng kết quả)
- 51 test (`python -m pytest qa -q`) chạy trên dữ liệu tổng hợp. `qa_a_dev.py` đã chạy trên artifact DEV thật của A (30/11): 76 PASS, 2 WARN, 0 FAIL, 28 INFO (`docs/qa_a_dev_report.json`). Hai WARN: FINAL = B3 nên cặp FINAL−B3 bằng 0; dung sai REDUCED 1e-12 cần nhóm xác nhận. `qa_a_run.py` (V3) chưa chạy trên đầu ra thật.
- Mục "approver khác tác giả" PASS chỉ vì chuỗi tên khác nhau, không chứng minh kiểm duyệt độc lập.
- Nếu lần chạy thật báo FAIL lạ, kiểm tra script trước, rồi mới kết luận lỗi ở kết quả của A.
- `docs/qa_baseline_report.json` và `docs/qa_b_val.json` là kết quả kiểm ngày 24–25/11 trên pipeline cũ. Đây là lịch sử, không phải kết quả cuối.
- Con số chính thức nằm ở kết quả A4 V4 DEV (30/11): B3 AP validation 0,4258, REDUCED = A3-10.
- Công cụ QA không thay thế phê duyệt của con người. Người duyệt DEV hiện ghi là tác giả A, nên nhóm cần bổ sung xác nhận của QA.
---

## 6. Phân công Nhóm Thực hiện

| Thành viên | Vai trò | Nhiệm vụ chính |
| :--- | :--- | :--- |
| **Bùi Ngọc Phú Hưng (A)** | Lead Modeling | Cơ sở lý thuyết, huấn luyện mô hình cải tiến (`E4–E10`), SHAP |
| **Trần Tuấn Thành (B)** | Data & Pipeline | Khám phá dữ liệu (EDA), tiền xử lý, chia tập phân tầng `70-15-15` |
| **Đinh Gia Phong (C)** | Baseline & Report | Huấn luyện mô hình cơ sở (`E0–E3`), tổng hợp bảng kết quả, viết báo cáo |
| **Ngô Khánh Ngân (D)** | QA-Admin & AI Log | Quản trị Git, kiểm soát chống rò rỉ dữ liệu, smoke test tái lập, AI Usage Log (`SP3`) |