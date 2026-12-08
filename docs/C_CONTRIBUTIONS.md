# Thành viên C – Đinh Gia Phong

## Phạm vi đóng góp

| Hạng mục | Sản phẩm trực tiếp | Minh chứng |
|---|---|---|
| Khảo sát tài liệu | Tổng quan, lựa chọn phương pháp, đối chiếu nghiên cứu Xie | SP1/SP2, tài liệu Zotero |
| Baseline | B0/B1/B2, DT; tuning và độ nhạy F1/F2 | `code/c_baseline.py`, `report/results/C_baseline/` |
| Xie | X1–X5 tái triển khai có điều chỉnh | `code/c_xie_reimpl.py`, `report/results/C_xie/` |
| S4 | RunGuard và kiểm thử tương thích synthetic | `code/c_run_guard.py`, `report/QA/C_S4/` |
| S7 | So sánh StratifiedKFold và GroupKFold cho LR/RF trên train | Notebook S7, `report/results/C_group_cv/`, `report/QA/C_S7/` |
| S8 | Công cụ paired bootstrap và visualization; kiểm thử synthetic | `code/c_bootstrap.py`, `code/c_make_figures.py`, notebook S8, `report/QA/C_S8/` |
| S9 | Kiểm toán ánh xạ nhãn giữa hai CSV | Notebook S9 Label Audit, `report/QA/C_S9/Label_Audit/` |
| S9.5 | Tổng hợp kết quả CV/validation lịch sử B/C, kiểm tra nguồn và metric | `code/c_aggregate_results.py`, notebook Result Aggregation, `report/results/C_aggregate/`, `report/QA/C_S9/Result_Aggregation/` |
| SP2 | Tổng hợp, diễn giải, IEEE/Zotero, biên tập báo cáo | SP2 của nhóm; đang review trước xuất PDF |
| SP3 | AI Usage Log cá nhân | Bàn giao D; không công khai lịch sử chat cá nhân tại đây |

## Phối hợp và giới hạn trách nhiệm

C sử dụng dữ liệu, shared split và các hàm pipeline của B, không nhận là sản phẩm riêng của C. A chịu trách nhiệm A4/A5, lựa chọn mô hình chính, bootstrap thực nghiệm và SHAP/LIME. D phụ trách QA nghiệm thu toàn nhóm và SP3. Các QA tại nhánh C là kiểm thử công cụ và kiểm chứng nội bộ của phần việc C, không phải reviewer authorization hay biên bản nghiệm thu độc lập.

C không thực hiện đánh giá holdout thật trong các nhiệm vụ trên. Việc tổng hợp S9.5 không tạo mô hình mới, không chọn FINAL, không đánh giá holdout.
