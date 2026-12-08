# B6 — Review: smoke test toàn pipeline, chạy lại từ đầu

**Ngày:** 25/11/2026 · **Người thực hiện:** B · **Đối tượng:** gói FINAL (gói A + pipeline B tham chiếu), bản `UET_CS2046_7_Nhom5-FINAL_B5.zip`
**Phạm vi:** dữ liệu **giả** (không có CSV Kaggle gốc trong phiên này). Đây là kiểm tra luồng chạy và tái lập, **không phải kết quả nghiên cứu**.

## 1. Cách chạy lại từ đầu

Thư mục trống → giải nén zip → tạo venv mới → cài đúng theo `RUN_GUIDE.md` §1 → `bash reproducibility/smoke_test.sh`.
Môi trường: Linux, Python 3.12.3 (A validate trên Python 3.11/macOS); thư viện đúng `reproducibility/requirements-smoke.txt`.

## 2. Kết quả

| Hạng mục | Kết quả |
|---|---|
| `pip check`; `verify_environment.py` | không lỗi; 11/11 thư viện khớp bản ghim |
| Cờ lệnh trong hướng dẫn (`run_a4/run_a5 --help`) | đủ 8 cờ A4 và 7 cờ A5 mà hướng dẫn dùng |
| Pytest gói A | **295 passed** (51 s) |
| Archive split chung (offline) | hợp lệ: 177.576/38.052/38.052, rời nhau, phủ đủ 253.680 dòng, hash khớp manifest |
| A4 → A5 (dữ liệu giả, `--quick --demo`) | chạy xong; `check_run_dir.py` đạt (chế độ thường) |
| `--official` với kết quả giả | bị từ chối (đúng) |
| A4 official trên CSV không chuẩn | bị cổng release chặn (đúng) |
| Pipeline B: dev, test (`B_FAST=1`), chặn chạy lại, vẽ hình | PASS |
| Pha TEST của B khi không có `B_ALLOW_TEST` | bị khóa (đúng) |
| `B_CANONICAL=1` trên dữ liệu giả | dừng, exit 1 (đúng) |
| `crosscheck_b_vs_a.py` | đạt khi AP lệch ≤ 0,01; bắt được khi cố tình lệch ~0,126 |
| Cấu hình chung: công thức MCC/F1-macro/F2 so với scikit-learn (200 ma trận nhầm lẫn ngẫu nhiên) | 2 test pass; sai lệch tối đa 1e-12 |
| `check_shared_config.py` (chạy giả) | ĐẠT ở chế độ thường; `--official` từ chối |
| **Tổng** | **REPO SMOKE TEST: PASS, 181 s** (log: `logs/b6_smoke_test_20261125.log`) |

## 3. Tái lập (chạy hai lần độc lập)

- **A4** (`--quick --demo`, cùng dữ liệu): `validation_metrics`, `test_metrics`, `validation_reference_metrics`, `feature_sets`, `ablation` **giống hệt từng byte**. Chỉ khác: `run_id` (ngẫu nhiên theo thiết kế), `mean_fit_time`, và xác suất `prob_B2` lệch tối đa **1,1·10⁻¹⁶** (Random Forest, `n_jobs=2`, sai số cộng dấu phẩy động). Mức này nhỏ hơn dung sai 1e-8 mà A5 dùng khi tái tính xác suất, nên không ảnh hưởng chỉ số hay ngưỡng.
- **Pipeline B (dev)**: `val_metrics.csv` (14 dòng × 23 cột) và `idx_train/val/test.npy` **giống hệt**.

## 4. Giới hạn của lần kiểm tra này

1. **Chưa chạy trên CSV thật**, nên chưa có số AP thật, chưa đối chiếu B với A trên số thật (`crosscheck_b_vs_a.py` mới được thử với dữ liệu mẫu).
2. Python 3.12/Linux, không phải 3.11/macOS của A. Kết quả số có thể lệch ở mức dấu phẩy động giữa hai nền tảng; cần chạy FINAL trên một môi trường duy nhất.
3. SHAP/LIME chưa được cài, ghim hay kiểm chứng.
4. Cổng release A4 vẫn **PENDING**; B6 không và không được phép mở nó.
5. Kết quả B2/B3/B4 trong repo là của mã 22/11 và đã lỗi thời.

## 5. Checklist B6 bản thật (nhóm làm khi có CSV và cổng release đã duyệt)

- [ ] `shared_splits/verify_shared_split.py --csv ...` PASS; SHA-256 CSV = `19f367e3…b1d0`.
- [ ] B chạy dev với `B_CANONICAL=1 B_SHARED_NPZ=...`: log in "dữ liệu KHỚP… split KHỚP… KHỚP từng phần tử".
- [ ] `crosscheck_b_vs_a.py` → "ĐỐI CHIẾU ĐẠT" (B0 trùng; B1–B3, A1 lệch ≤ 0,01 AP).
- [ ] A4 (`--trials 10 --cv 3 --shared-split-*`) rồi A5 (`--bootstraps 1000`) chạy **một lần** vào thư mục mới.
- [ ] `check_run_dir.py --official` đạt.
- [ ] Chạy lại lần 2 vào thư mục khác: mọi file chỉ số/ngưỡng giống hệt (trừ `run_id`, thời gian).
- [ ] Báo cáo ghi: test v9 đã từng xem; F2 là điều chỉnh có chủ đích; stacking/Optuna chưa làm; phiên bản thư viện lấy từ `versions.json`.

**Kết luận B6:** luồng chạy, kiểm tra tự động và tái lập trên dữ liệu giả **đạt**. B6 trên số liệu thật chưa thực hiện được và phụ thuộc quyết định mở cổng release.

---

## Phụ lục B6 — chạy lại từ đầu bản v5 (A4 V4 DEV), 29/11/2026

**Cách làm:** đóng gói tạm → giải nén vào thư mục trống → venv mới → `pip install -r reproducibility/requirements-smoke.txt` (+ `pip install --no-deps -e .`, `pip check`: không lỗi) → `bash reproducibility/smoke_test.sh`.
Linux, Python 3.12.3 (A4 DEV chính thức: Kaggle Python 3.13.18). Log: `logs/b6_clean_room_smoke_v5_20261129.log`.

| Hạng mục | Kết quả |
|---|---|
| Pytest gói A (V3 + V4) | **311 passed** (295 V3 + 16 V4) |
| `run_a4_dev.py --subject` của repo == `expected_authorization_subject.json` | trùng từng byte |
| Cổng cấp phép: thiếu approval → dừng, không tạo thư mục kết quả; template chưa điền → bị từ chối | đúng |
| A4 V4 DEV tổng hợp (32 cấu hình thật, 3.000 dòng giả) → `check_dev_run.py` | ĐẠT |
| 17 kiểm thử âm (`test_b5_tools.py`) | **17 passed** |
| `check_shared_config.py --dev-dir` | ĐẠT; `--official` từ chối DEV giả |
| Hồi quy V3 (A4→A5 giả, `--official` từ chối, cổng release) | giữ nguyên, PASS |
| Pipeline B: 8 unit test, chế độ một file, khóa test, chặn chạy lại | PASS |
| **Tổng** | **REPO SMOKE TEST: PASS** |

**Phát hiện trong lúc làm (đã xử lý):** sửa `requirements-final.txt` giữa lúc pytest đang chạy làm 16 test của A fail ("A4 source-code identity differs"). Nguyên nhân: provenance V3 băm mọi `requirements*.txt` ở gốc repo.
File được chuyển thành `reproducibility/requirements-smoke.txt` (ngoài tập bị băm) và mọi tham chiếu được cập nhật.

**Giới hạn:** vẫn chưa chạy trên CSV thật và trên Python 3.13.18/Kaggle; `check_dev_run.py` chưa từng thấy kết quả thật. Cell kiểm thử trên Kaggle và lần chạy DEV thật là bước kiểm chứng còn lại.
