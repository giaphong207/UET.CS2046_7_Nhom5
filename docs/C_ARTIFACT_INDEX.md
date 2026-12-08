# Danh mục minh chứng của C

Đường dẫn tính từ gốc branch Phong. Các ZIP minh chứng được giữ nguyên byte, chỉ chuẩn hóa tên file bên ngoài.

| Hạng mục | Tệp hoặc thư mục chính | Vị trí nội dung trong SP2 |
|---|---|---|
| Baseline B0–B2 | `report/results/C_baseline/results_C_baseline_none.csv`, `tune_C_*.csv` | Ch. 6.1, Phụ lục C |
| Decision Tree | `report/results/C_baseline/results_C_appendix_decision_tree.csv`, `tune_C_decision_tree.csv` | Ch. 6.7, Phụ lục B/C |
| F1/F2 | `report/results/C_baseline/sensitivity_F1/results_C_baseline_none.csv` và CSV Max F2 | Ch. 6.6, Phụ lục E |
| Xie X1–X5 | `report/results/C_xie/results_C_xie_appendix_X1_X3_X4.csv`, `results_C_xie_appendix_X2_X5.csv`, `tune_C_X*.csv` | Ch. 6.7, Phụ lục A/C |
| S4 | `report/QA/C_S4/S4_QA_REPORT.json`, `environment.json`, `source_hashes.json`, `S4_QA_Evidence.zip` | Ch. 5.8, Phụ lục D |
| S7 | `report/results/C_group_cv/s7_model_comparison.csv`, `s7_overlap_summary.csv`, `s7_fold_audit.csv`; `report/QA/C_S7/S7_QA_REPORT.json`, `S7_QA_Evidence.zip` | Ch. 3.6, 5.2, 6.6, Phụ lục D/E |
| S8 | `report/QA/C_S8/S8_QA_Evidence.zip`, `S8_QA_REPORT.json` | Ch. 5.6, 5.8, Phụ lục D |
| S9 | `report/QA/C_S9/Label_Audit/label_cross_tabulation.csv`, `label_hypothesis_results.csv`, `S9_LABEL_AUDIT_REPORT.json` | Ch. 1.2, 3.3, Phụ lục D/E |
| S9.5 | `report/results/C_aggregate/` (27 đầu ra), `report/QA/C_S9/Result_Aggregation/S9_5_QA_Evidence.zip`, `aggregation_qa_report.json` | Ch. 5.7–5.8, Phụ lục D/E |
| Zotero | `docs/references/C6_Zotero_BRFSS_Diabetes_V3.json`, `C6_IEEE_Bibliography_V3.rtf` | Tài liệu tham khảo |

## SHA-256 của ba gói gốc bổ sung

| ZIP | SHA-256 |
|---|---|
| `S4_QA_Evidence.zip` | `2bdf73a80b1428cea82f38fe93b785db656ac117b9ff0da6e44a1ce793f3f490` |
| `S7_QA_Evidence.zip` | `9a156de957b6dfb3391b3bc4ee0649fa4b50285dce93db65ab32b4fb79a64a11` |
| `S9_5_QA_Evidence.zip` | `07efc024ae26d0a194a46307bb0e0057a4cc38416cbb878685aa0c9aee6b961a` |


S7 có 21 mục trong manifest gốc; bốn tệp trung gian nằm trong ZIP: `group_ids_train.npy`, `s7_cv_splits.npz`, `s7_lr_oof_predictions.npz`, `s7_rf_oof_predictions.npz`. Giải nén ra thư mục riêng để đối chiếu manifest, không đè lên Git. S9.5 có 78 mục manifest, gồm snapshot nguồn lịch sử; SHA ZIP khớp `.sha256` đã lưu. S4 có các JSON tương ứng về nội dung với bản lưu Git, không đồng nhất byte; giữ cả hai.

Notebook Baseline/Xie/S4 giữ nguyên nội dung lịch sử. Notebook V1/V2 dùng 227.908 dòng và thuộc `notebooks/legacy/`, không dùng làm phương pháp V4. Không sửa các README gốc nằm trong registry/manifest; tài liệu này bổ sung trạng thái hiện hành.

Tài liệu SP2/Protocol bản nộp và hồ sơ A4/A5/B5/B6/QA chung được dẫn chiếu tại repository tích hợp của nhóm sau nghiệm thu; không sao chép hoặc nhận là sản phẩm cá nhân C.
