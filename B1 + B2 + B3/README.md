> **v18 (mã 2026-11-25.3; mỗi script chạy được một mình trên Kaggle/Colab, `runlog` nhúng sẵn). Gồm v17 (mã 2026-11-25.2):** sửa điều kiện thẳng hàng 3 lớp (`Diabetes_012 == 2`, 21 cột trùng tên/thứ tự/giá trị) và ablation dedup/majority fold-local. Kết quả DEV cũ (mã 22/11) đã chuyển vào `report/results/_archive_code_2026-11-22/`; **cần chạy lại DEV B2/B3 và B4 trên CSV thật** (xem CHANGELOG). Pha TEST của pipeline B bị khóa (FINAL = gói A).

# UET CS2046 – Nhóm 5: Dự đoán tiểu đường (BRFSS 2015)

Pipeline + xử lý mất cân bằng lớp cho bài toán phân loại 2 lớp
(`Diabetes_binary`, 86,1 / 13,9) trên bộ dữ liệu Diabetes Health Indicators
(BRFSS 2015, 253.680 dòng), kèm nghiệm phụ 3 lớp.

## Cấu trúc thư mục

| Thư mục / file | Nội dung |
|---|---|
| `code/b1_eda.py` | **B1** – EDA: duplicate, label noise, correlation, lift, insight cho B3 |
| `code/b2_b3_pipeline.py` | **B2 + B3** – pipeline reproducible: tiền xử lý (giữ đủ 253.680 dòng, không dedup), split 70/15/15 stratified seed 42, ma trận 5 model × 5 resample (CV trong fold), ngưỡng khoá trên VAL, paired bootstrap, nghiệm phụ 3 lớp |
| `code/b4_feature_selection.py` | **B4** – chọn lọc đặc trưng (filter / embedded / wrapper) trong fold, cùng split B2/B3, k ∈ {21,15,10,5} theo đề cương §2.2, tiêu chí tập rút gọn ΔAP ≤ 0,01, permutation importance để A đối chiếu SHAP |
| `code/make_report_figures.py` | Vẽ biểu đồ B2/B3 từ CSV → `report/figures/B2_B3/` |
| `report/SP1_survey_report.md` | **SP1** – khảo sát phương pháp & quyết định (cơ sở học thuật cho B2/B3/B4), kèm `report/references.bib` (15 mục) |
| `report/B1_EDA_report.md` | Báo cáo B1 |
| `report/B2_B3_experiment_report.md` | Báo cáo B2/B3 (protocol + kết quả + thống kê) |
| `report/B4_feature_selection_report.md` | Báo cáo B4 |
| `report/results/B1/` | CSV correlation + lift của 3 tệp (B1) |
| `report/results/B2_B3/` | Bước dev: 9 CSV (`grid_model_x_resample`, `ablation_preprocessing`, `hyperparams_search`, `val_metrics`, `data_quality_stats`, `group_split_sensitivity`, …) + `locked_config.json` + 3 file `.npy` (chỉ số split). Bước test sẽ thêm `final_test_metrics.csv`, `bootstrap_ci.csv`, `subgroup_age_sex.csv`, `test_predictions.npz`, `test_phase_done.json`. Nhật ký chạy tự ghi vào `run_log_dev.txt` / `run_log_test.txt` (cùng thư mục) |
| `report/results/B4/` | Bước dev: CV theo phương pháp × k, cấu hình chọn, danh sách 10 và 15 biến, permutation importance, `b4_val_metrics.csv`, `b4_locked_config.json`. Bước test sẽ thêm `b4_final_test_metrics.csv`, `b4_bootstrap_ci.csv` |
| `report/figures/B1/` `B2_B3/` `B4/` | Biểu đồ từng task (27 hình B1; B2/B3: 5 hình sau dev + 6 hình sau test; 2 hình B4) |
| `requirements.txt` | Thư viện (ghim trùng lock A4 V4: numpy 2.4.6, scikit-learn 1.9.1, xgboost 3.2.0, ... + imbalanced-learn 0.14.2). **Lưu ý:** kết quả 28/11 chạy trên Kaggle mặc định (xgboost 3.4.1), chưa chạy lại bằng bản ghim này |

## Kết quả SP1 (decision log)

Mọi lựa chọn trong SP2 đều có cơ sở trong `report/SP1_survey_report.md` (mục 3, bảng D1–D9):
chọn AP làm chỉ số chính [5], chọn class_weight [3][4], XGBoost làm model chính [17],
majority-vote cho label noise [12], selector-in-fold cho B4. SP1 là "báo cáo khảo
sát + trích dẫn" — các report B* là "báo cáo kết quả thực nghiệm".

## Dữ liệu

Dataset Kaggle: **`diabetes-health-indicators-dataset`** (Alex Teboul / CDC BRFSS 2015).

Chạy trên Kaggle: *Notebook → File → Add Input* → chọn dataset đó. Cả 3 file
(`diabetes_012`, `diabetes_binary`, `diabetes_binary_5050split`) nằm cùng folder.
Khi chạy local, đặt file vào `./data/` (script tự tìm `input/`, `data/`, `/kaggle/input`).

## Đối chiếu với đề cương (De_cuong_Diabetes.pdf)

| Yêu cầu đề cương | Nơi thực hiện |
|---|---|
| §4.4 B0 Dummy classifier (mốc mất cân bằng) | `code/b2_b3_pipeline.py` → `build_model("dummy")`, có trong grid + bootstrap `primary_vs_dummy` |
| §4.2.2 Chuẩn hóa biến cho Logistic Regression | `build_model("logistic")` → `Pipeline([StandardScaler, LogReg])` (mô hình cây không chuẩn hóa) |
| §3 Đường Precision–Recall và ROC | `code/make_report_figures.py` → `b2b3_precision_recall_curve.png`, `b2b3_roc_curve.png` (từ `test_predictions.npz`) |
| §3.1 Mã băm dữ liệu | `b2_b3_pipeline.py` → `file_digest()` (SHA-256 toàn file + size), in ra log và lưu trong `locked_config.json` |
| §2.2 So sánh 21 vs {15,10,5} biến; mục tiêu tìm tập rút gọn AP giảm ≤ 0,01 | `code/b4_feature_selection.py` → `K_GRID=[21,15,10,5]`, `DELTA_TOL=0.01`, quy tắc chọn ưu tiên tập rút gọn nhỏ nhất trong dung sai |
| §4.1 Đánh giá chia theo nhóm vector trùng | `b2_b3_pipeline.py` bước dev §7.6 → `group_split_sensitivity.csv` (GroupKFold theo hash vector, **chỉ trên TRAIN**) + figure |
| §4.6 Kết quả theo nhóm tuổi/giới (kèm số mẫu) | `b2_b3_pipeline.py` bước test → `subgroup_age_sex.csv` + figure |
| §4.6 Paired bootstrap 1.000 lần trên cùng test | `b2_b3_pipeline.py` bước test → `bootstrap_ci.csv` |
| §4.5 Báo cáo ở ngưỡng 0,5 và ngưỡng tối ưu trên validation. **Điều chỉnh có chủ đích:** đề cương ghi F1, nhóm chọn **F2 (β=2)** vì bỏ sót tốn hơn cảnh báo nhầm; F1 vẫn được báo cáo (`f1_class1`) | `final_test_metrics.csv` (2 `threshold_rule`; cột `config` = B0…B3, A1) |
| §4.4 B0–B3 là đối chứng **không trọng số**; A1 = ứng viên + chiến lược đã chọn | `CONFIGS` trong `b2_b3_pipeline.py` (B1/B2/B3 luôn `none`; A1 dùng `best_strategy`) |
| §4.3 Tune cùng chiến lược, khóa trước khi test | bước dev → `locked_config.json`; bước test chỉ đọc file này |
| §3.1 Lưu seed, chỉ số chia tập, phiên bản thư viện | `requirements.txt` (đã ghim phiên bản), `results/B2_B3/idx_*.npy`, cột `seed` trong mọi CSV |
| §1.3 / §4.4 Bài nền Xie et al. 2019 | `report/SP1_survey_report.md` §2.7 + `references.bib` [16] — **không so trực tiếp số liệu** (khác dữ liệu & protocol) |

## Cài đặt & chạy

Pipeline chạy **2 bước**: `dev` (không đụng test) → nhóm xem kết quả và **khóa** → `test` (chạy đúng một lần).
Bước được chọn bằng biến môi trường `B_PHASE` (mặc định `dev`, nên chạy nhầm cũng không chạm test).

```bash
pip install -r requirements.txt
python code/b1_eda.py                                   # B1: EDA 3 file CSV (~1 phút)

# --- BƯỚC DEV: tune (không trọng số), ablation, ma trận, chọn chiến lược, độ nhạy nhóm vector (TRAIN), ngưỡng F2 (VAL)
B_PHASE=dev python code/b2_b3_pipeline.py                # ~30 phút CPU -> locked_config.json, val_metrics.csv
B_PHASE=dev python code/b4_feature_selection.py          # ~6 phút, chạy SAU B2/B3 dev -> b4_locked_config.json

# --- Nhóm xem val_metrics.csv + locked_config.json, thống nhất, KHÓA ---

# --- BƯỚC TEST: đúng một lần, theo cấu hình đã khóa
B_PHASE=test python code/b2_b3_pipeline.py               # -> final_test_metrics.csv, bootstrap_ci.csv, test_predictions.npz, subgroup_age_sex.csv
B_PHASE=test python code/b4_feature_selection.py         # -> b4_final_test_metrics.csv, b4_bootstrap_ci.csv
python code/make_report_figures.py                       # vẽ figures B2/B3 (chạy từ thư mục gốc repo)
```

Trong Kaggle notebook: đặt `os.environ["B_PHASE"] = "test"` ở cell trước khi chạy script. Sau khi test chạy xong, script ghi
`test_phase_done.json` và **từ chối chạy lại** trừ khi đặt `B_ALLOW_RETEST=1` (phải ghi lý do vào báo cáo).
**Chạy bước test trên Kaggle (làm đúng một lần).** Pipeline đọc/ghi theo đường dẫn tương đối `report/results/...` trong thư mục làm việc (`/kaggle/working`). Nếu mở notebook/phiên mới, thư mục này trống, nên phải đặt lại các file đã khóa **trước** khi chạy test:

- `report/results/B2_B3/`: `locked_config.json`, `idx_train.npy`, `idx_val.npy`, `idx_test.npy`
- `report/results/B4/`: `b4_locked_config.json`

(lấy từ repo, ví dụ thêm repo làm Kaggle Dataset rồi `cp -r` vào `/kaggle/working/report/results/`). Thứ tự: B2/B3 test trước hoặc sau B4 test đều được, nhưng B4 test cần `B2_B3/locked_config.json` để đọc chiến lược và siêu tham số. Script tự kiểm tra mã băm dữ liệu và split; thiếu hoặc sai file thì dừng với thông báo lỗi trước khi chạm test. Sau khi xong, tải **toàn bộ** `report/results/` và `report/figures/` về, commit lên repo (gồm `test_phase_done.json` và `b4_test_phase_done.json`).

Bản code đang dùng được in ở dòng `[version]` đầu log và lưu trong `locked_config.json` (xem `CHANGELOG.md`).

**Smoke test (B5/B6):** `bash tests/smoke_test.sh` chạy toàn pipeline dev→test trên dữ liệu giả trong thư mục tạm (không đụng kết quả thật). `B_FAST=1` bỏ bootstrap.

> **Ghi chú XGBoost:** mô hình boosting chính (B3/A1) là XGBoost, chạy **CPU** với `tree_method="hist"` (không dùng GPU để ngưỡng khóa ở bước dev tái lập đúng ở bước test). XGBoost không có `class_weight`, nên chiến lược `class_weight` được cài bằng trọng số mẫu theo lớp (`balanced`, tương đương).

## Protocol (công bằng giữa các thành viên A/B/C)

- Chỉ số chính: **AP (Average Precision)** — bất biến theo ngưỡng, phù hợp 86/14.
- Ngưỡng: so `0,5` (mặc định) và **ngưỡng F2 (β = 2) tối ưu chọn trên VAL rồi khoá** —
  test set không bao giờ tham gia chọn tham số.
- **Siêu tham số: tune không trọng số lớp** (GridSearch 3-fold trên train, theo AP) rồi dùng chung cho B3 và A1.
- **Đối chứng và cải tiến tách bạch:** B0 Dummy, B1 Logistic, B1b Decision Tree, B2 Random Forest, B3 XGBoost đều **không trọng số**; **A1 = ứng viên (XGBoost; thêm Stacking để tham khảo) + chiến lược mất cân bằng đã chọn**; A2 = A1 + ngưỡng F2 (cột `threshold_rule`); A3 = A2 + đặc trưng rút gọn (B4).
- **Test chạy đúng một lần** sau khi nhóm khóa `locked_config.json`; chạy lại bị chặn (xem mục "Cài đặt & chạy").
- Resample **luôn nằm trong fold CV / trên tập train** (không leakage).
- Seed = 42 ở mọi bước ngẫu nhiên; chỉ số split lưu trong `report/results/B2_B3/idx_*.npy`
  (B4 đọc lại file này để giữ cùng split; nếu thiếu thì tự tách mới — deterministic seed 42; nếu kích thước không khớp dữ liệu thì B4 dừng với thông báo lỗi).
- A/C thay model: chỉ sửa hàm `build_model()` (PHẦN 5 trong `code/b2_b3_pipeline.py`
  và `code/b4_feature_selection.py`), không sửa tiền xử lý, split, ngưỡng hay đánh giá.
- **N_JOBS = 2** ở mọi script (Kaggle chỉ có 2 CPU — `n_jobs=-1` gây overhead
  thread vượt trội, không tăng tốc).

## Kết quả chính (từ `report/results/`)

**Trạng thái:** bước **dev đã chạy lại 28/11** với mã `2026-11-25.3` (Kaggle, XGBoost; B2/B3 mất 1.665 giây ≈ 28 phút, B4 241 giây). **Pha test của pipeline B bị khóa**: held-out chỉ đánh giá ở A4/A5 (FINAL release đang PENDING), nên chưa có số test, bootstrap và phân tích nhóm tuổi/giới ở đây.

Protocol: giữ đủ **253.680 dòng** (không dedup, không đổi nhãn), split 177.576 / 38.052 / 38.052, ngưỡng F2 (β = 2), 3-fold CV.

- **Tái lập:** so với DEV 22/11 (mã 22.1), DEV 28/11 (mã 25.3) cho `val_metrics.csv` giống hệt 14/14 dòng, cùng siêu tham số, và B4 giống hệt toàn bộ CSV; chỉ đổi SMOTE/ADASYN, ablation (fold-local) và nghiệm phụ 3 lớp. Nhật ký: `report/results/B2_B3/run_log_dev.txt`, `report/results/B4/run_log_dev.txt`. B3 trùng B3 của A4 DEV đến 4 chữ số (xgboost 3.2.0 so với 3.4.1).
- Dữ liệu: 227.908 vector đặc trưng khác nhau; 25.772 dòng (10,16%) là bản sao theo đặc trưng; 1.566 nhóm vector có nhãn mâu thuẫn (5.218 dòng, 2,06%); bỏ phiếu đa số sẽ đổi 1.640 nhãn (0,65%) (`data_quality_stats.csv`).
- Siêu tham số (tune không trọng số, 12 cấu hình): XGBoost `n_estimators=150, lr=0,1, max_depth=4` (hai tham số nằm ở biên nhỏ nhất của lưới); RF `n_estimators=300, max_depth=12`.
- Chiến lược chọn: **class_weight** (CV-AP 0,4360; recall lớp bệnh ở ngưỡng 0,5 tăng 0,167 → 0,795). SMOTE/ADASYN không vượt `class_weight` (0,4294 / 0,4253) và chậm 2,5–7,9 lần.
- **Trên VAL, sau khi chọn ngưỡng F2, B3 (không trọng số) và A1 (class_weight) gần như trùng nhau** (AP 0,4258 so với 0,4256; F2 0,603 so với 0,604): `class_weight` phần lớn chỉ dịch ngưỡng. F2 của các mô hình chính chỉ nằm trong 0,598–0,604 (mốc "đoán tất cả là bệnh" = 0,447), nên AP/AUC mới phân biệt mô hình.
- Độ nhạy với trùng lặp (đề cương §4.1, chỉ TRAIN): CV-AP stratified 0,4360 và GroupKFold theo nhóm vector trùng 0,4350 → không thấy dấu hiệu lạc quan do bản sao (`group_split_sensitivity.csv`).
- B4 (đề cương §2.2): quy tắc dung sai ΔAP ≤ 0,01 chọn **10 đặc trưng (xgb_gain, ΔCV-AP −0,0044)**, giữ cả Sex; trên VAL tập này giảm AP 0,0030. Tập 15 biến (có danh sách `b4_k15_features.csv`) gần như không mất gì trên VAL. Ý nghĩa thống kê chờ bootstrap trên test. Giữ 21 biến làm mô hình chính; hai tập rút gọn báo cáo như ablation A3. Permutation importance là bộ khung để A đối chiếu với SHAP.
- **Held-out (không thuộc pipeline B):** bảng test, bootstrap 5 cặp, confusion matrix, PR/ROC, nhóm tuổi/giới chạy ở A4/A5 sau khi nhóm mở FINAL release.
- **Cấu hình pipeline B:** Logistic và Decision Tree để tham số mặc định, lưới XGBoost 12 cấu hình (không mở rộng) — ghi là giới hạn (B2/B3 §8b). Baseline chính thức B0–B2 và B3 theo V4 do A4 tune; B2/B3 của B trùng A4 DEV đến 4 chữ số.

## Ghi chú về `idx_*.npy`

Ba file chỉ số split (`idx_train.npy`, `idx_val.npy`, `idx_test.npy`) do
`b2_b3_pipeline.py` sinh ra khi chạy — được commit trong
`report/results/B2_B3/` (bộ canonical, một bản duy nhất). `b4_feature_selection.py`
đọc từ đây; nếu thiếu thì tự tách mới (deterministic, seed 42 → trùng số); nếu có nhưng không khớp số dòng dữ liệu (ví dụ file cũ từ lần chạy dedup) thì dừng với thông báo lỗi.

## Tái lập

Chạy lại các script trên cùng môi trường + seed 42 → số trong `report/results/*/*.csv`
phải trùng tuyệt đối. Bằng chứng lần chạy nằm trong `report/results/*/run_log_*.txt`
(mã băm dữ liệu, phiên bản mã, thời gian, số liệu in ra).
