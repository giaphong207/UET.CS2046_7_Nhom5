# Hướng dẫn tái lập và kiểm chứng – thành viên C

## 1. Nguyên tắc

Ưu tiên kiểm tra các artifact đã lưu. Không chạy thêm holdout thật; không bật `--final` hoặc `--approved-final` trong các lệnh tái lập hiện tại. Không ghi đè kết quả gốc. Các lệnh minh họa dưới đây được đối chiếu với CLI, chưa chạy lại trong lượt biên soạn tài liệu.

## 2. Chuẩn bị

1. Tải/clone branch Phong. Dùng terminal tại gốc repository (Kaggle hoặc môi trường tương thích).
2. S4 được ghi nhận trên Python 3.13.18 và các phiên bản trong `requirements_C_S4.txt`. Kiểm tra môi trường trước khi cài; tệp này không phải lock đầy đủ. S9.5 chỉ yêu cầu numpy/pandas theo requirements riêng.
3. Với baseline/Xie, cần snapshot B v15 phù hợp S4: `b2_b3_pipeline.py`, `runlog.py` và các index tương ứng. Đối chiếu `report/QA/C_S4/source_hashes.json`. Không mặc định B5 v5.4 là cùng source. Lịch sử runtime các lượt CV/validation cũ chưa được khóa đầy đủ; S4 là kiểm thử tương thích, không đảm bảo tái tạo nguyên trạng số liệu lịch sử.
4. Dữ liệu thật: tải CSV nhị phân từ Kaggle; giữ nguyên thứ tự và SHA-256. Dùng shared split của B, không tự tạo split mới. Cần các file `idx_train.npy`, `idx_val.npy`, `idx_test.npy` (chỉ số dùng kiểm tra phân chia, không chạy đánh giá test).
5. Các đường dẫn `/path/to/...` bên dưới là ví dụ, cần thay bằng đường dẫn thực. `outputs/` là thư mục local mới; dùng tên khác nếu đã tồn tại.

## 3. Kiểm thử nhanh S4 (synthetic)

```bash
python code/c_baseline.py --b-code "/path/to/B_v15/code" --synthetic --quick --appendix-dt --out-dir outputs/s4_baseline
python code/c_xie_reimpl.py --b-code "/path/to/B_v15/code" --synthetic --quick --out-dir outputs/s4_xie
```

Đây là smoke test riêng, không tự động tương đương toàn bộ 17 kiểm thử. Notebook `notebooks/AI_MIDTERM_Phong_Baseline_Xie_S4_QA.ipynb` chứa các bước lịch sử và kiểm thử S4; đọc từng cell, điều chỉnh đường dẫn Kaggle, chỉ chạy phần synthetic khi cần kiểm tra guard. Không Run All notebook lịch sử khi chưa kiểm tra phạm vi. ZIP S4 lưu cả các kết quả synthetic với tên `final/`; đó không phải holdout BRFSS.

## 4. Baseline và Xie (DEV, khi cần tái lập)

Sau khi xác minh snapshot B, CSV và split:

```bash
python code/c_baseline.py --b-code "/path/to/B_v15/code" --idx-dir "/path/to/shared_indices" --data "/path/to/diabetes_binary_health_indicators_BRFSS2015.csv" --beta 2 --appendix-dt --out-dir outputs/baseline_F2
python code/c_baseline.py --b-code "/path/to/B_v15/code" --idx-dir "/path/to/shared_indices" --data "/path/to/diabetes_binary_health_indicators_BRFSS2015.csv" --beta 1 --out-dir outputs/baseline_F1
python code/c_xie_reimpl.py --b-code "/path/to/B_v15/code" --idx-dir "/path/to/shared_indices" --data "/path/to/diabetes_binary_health_indicators_BRFSS2015.csv" --beta 2 --out-dir outputs/xie_F2
```

Không dùng `--quick` hay `--skip-tune` cho đối chiếu kết quả đầy đủ. Kết quả CV/validation mới (nếu chạy) lưu riêng và không dùng để chọn lại FINAL. So với CSV gốc; khác biệt môi trường hoặc code cần ghi nhận, không sửa số liệu cũ.

## 5. S7 – Group-vector CV

- Notebook: `notebooks/AI_MIDTERM_Phong_S7_Group_Vector_CV.ipynb`.
- Chuẩn bị CSV nhị phân và `idx_train.npy` đúng hash theo `report/QA/C_S7/s7_run_config.json`; kiểm tra các đường dẫn Kaggle trong notebook. Chỉ sử dụng train, LR/RF cố định, 3 folds; không retune hay chọn threshold.
- Để hậu kiểm không huấn luyện lại, giải nén `report/QA/C_S7/S7_QA_Evidence.zip` vào thư mục riêng; dùng `S7/sha256_manifest.json` để kiểm tra toàn bộ tệp, đọc OOF, fold audit và báo cáo metrics đã tính lại. Không thay file gốc.
- So với `S7_QA_REPORT.json`: 11/11 kiểm tra, AP/AUC 12/12 mỗi loại; vector overlap 19.078 → 0. Các số này thuộc train-CV.

## 6. S8 – Bootstrap và visualization (synthetic)

Giải nén `report/QA/C_S8/S8_QA_Evidence.zip` vào thư mục riêng; chuyển đến thư mục chứa `c_bootstrap.py`, `c_make_figures.py`, `synthetic_inputs/`. Đọc `report/QA/C_S8/README_S8.md`. Ví dụ:

```bash
python c_bootstrap.py --file-a synthetic_inputs/synthetic_predictions_A.npz --model-a synthetic_A --file-b synthetic_inputs/synthetic_predictions_B.npz --model-b synthetic_B --out-dir demo/bootstrap
python c_make_figures.py --file-a synthetic_inputs/synthetic_predictions_A.npz --model-a synthetic_A --file-b synthetic_inputs/synthetic_predictions_B.npz --model-b synthetic_B --bootstrap-dir demo/bootstrap --out-dir demo/figures --scope "SYNTHETIC ONLY"
```

S8: 1.000 valid replicates, seed 42, AP/ROC-AUC, delta B − A, skip/redraw mẫu một lớp. A5 dùng AP/F2, 1.000 attempts, không lấy bù. Không sử dụng S8 thay bootstrap A5.

## 7. S9 – Label Audit

Notebook `notebooks/AI_MIDTERM_Phong_S9_Label_Audit.ipynb`. Chuẩn bị hai CSV nhị phân và ba lớp; kiểm tra hash trong `S9_LABEL_AUDIT_REPORT.json`, đối chiếu 21 đặc trưng và thứ tự. Expected: 0 sai khác với `Diabetes_binary == (Diabetes_012 == 2)`; 4.631 sai khác nếu gộp tiền đái tháo đường. Không huấn luyện, không thay nhãn/index.

## 8. S9.5 – Tái lập tổng hợp, không cần raw data

Giải nén `report/QA/C_S9/Result_Aggregation/S9_5_QA_Evidence.zip` vào một thư mục riêng. Xác minh SHA ZIP và manifest; dùng đúng snapshot, không thay bằng CSV B v19/v5.4. Từ gốc repository:

```bash
python -m pip install -r report/QA/C_S9/Result_Aggregation/requirements.txt
python code/c_aggregate_results.py --input-root "/path/to/extracted/S9_5/inputs/S9_5_inputs" --out-dir outputs/s9_5_reproduced
```

Không dùng `python -O`; output mới hoặc rỗng, nằm ngoài input. Expected: 26 CSV + 1 JSON. So SHA đầu ra với gói gốc; 27/27 byte-identical là kết quả đã ghi nhận trong môi trường kiểm thử trước đây, không cam kết mọi nền tảng. Chỉ chế độ input đã giải nén được kiểm chứng trong QA gốc.

## 9. Kiểm tra SHA-256 trên Windows (PowerShell)

Ví dụ ở gốc repository:

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath 'report/QA/C_S9/Result_Aggregation/S9_5_QA_Evidence.zip'
Get-FileHash -Algorithm SHA256 -LiteralPath 'report/QA/C_S7/S7_QA_Evidence.zip'
Get-FileHash -Algorithm SHA256 -LiteralPath 'report/QA/C_S4/S4_QA_Evidence.zip'
```

So với `docs/C_ARTIFACT_INDEX.md`; các manifest trong ZIP giữ nguyên. Đọc `docs/C_KNOWN_LIMITATIONS.md` trước khi diễn giải kết quả.
