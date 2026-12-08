# Kết quả DEV cũ — mã 2026-11-22.1 (ĐÃ LỖI THỜI, chỉ lưu để tham chiếu)

Không dùng cho báo cáo hay tích hợp. Lý do:
- `locked_config.json` dùng mã băm 1 MB đầu (định dạng cũ); mã hiện tại yêu cầu SHA-256 toàn file + `idx_sha256`.
- Các dòng SMOTE/ADASYN trong `grid_model_x_resample.csv` không hợp lệ (cột nhị phân bị nội suy ra giá trị lẻ; sửa từ mã 2026-11-24.2).
- Ablation tiền xử lý và nghiệm phụ 3 lớp được tạo trên phạm vi cũ (sửa từ 2026-11-24.2 và 2026-11-25.2: fold-local; điều kiện 3 lớp `== 2`).
Chạy lại: `B_PHASE=dev` cho `b2_b3_pipeline.py` rồi `b4_feature_selection.py`; kết quả mới ghi vào `report/results/B2_B3` và `B4`.
