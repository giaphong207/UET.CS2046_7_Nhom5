# Baseline của C – hướng dẫn hiện hành (08/12/2026)

README gốc (`README.md`) là nguồn lịch sử SRC032 của S9.5; giữ nguyên nội dung và mã băm. Tài liệu này bổ sung trạng thái sử dụng hiện tại.

- Kết quả của C: B0–B2, Decision Tree, X1–X5 trên validation; CV và Max F2/F1 sensitivity. Không có lượt holdout thật của C.
- B3 đã có trong A4 DEV; FINAL = B3 và REDUCED = A3-10 theo selection lock của A. Đánh giá A5 ngày 06/12 là exploratory, chưa có reviewer authorization độc lập.
- AP baseline B0–B2 trong A4 và C khớp đến bốn chữ số đã báo cáo; không suy ra score giống nhau. Kết quả đối chứng của C giữ riêng.
- Không làm theo lệnh FINAL trong README lịch sử. Chỉ sử dụng hướng dẫn DEV/synthetic tại [C_REPRODUCIBILITY.md](../../../docs/C_REPRODUCIBILITY.md); không mở thêm holdout, không sửa artifact.
- S4 đã kiểm thử tương thích với B v15. Không tự đổi sang B5 v5.4 để tuyên bố tái lập lịch sử.
- Bảng số liệu và CSV gốc giữ nguyên. Các giới hạn về môi trường, dữ liệu và quản trị xem [C_KNOWN_LIMITATIONS.md](../../../docs/C_KNOWN_LIMITATIONS.md).
