# Lịch sử và cập nhật hồ sơ C

Các mốc dưới đây mô tả hồ sơ đã lưu, không phải lịch sử commit Git đã xác minh.

| Mốc | Nội dung |
|---|---|
| Baseline V1/V2 | Notebook lịch sử, 227.908 dòng; không dùng làm pipeline chính V4 |
| Baseline v3/Xie | Giữ đầy đủ 253.680 dòng; shared split, CV-AP; F2 chính và F1 sensitivity |
| S4 | B v15, kiểm thử synthetic và RunGuard; lưu source hashes, môi trường, kết quả 17/17 |
| 25/11/2026 | S7 train-only Group-vector CV, so sánh LR/RF |
| S8 | Paired bootstrap/visualization synthetic; 25/25 kiểm thử |
| 26/11/2026 | S9 kiểm toán nhãn; 0 sai khác diabetes-only |
| S9.5 | Tổng hợp nguồn lịch sử B/C; 10/10 QA, 27/27 đầu ra byte-identical |
| 07–08/12/2026 | Protocol V4 tổng hợp sau thực nghiệm; nhóm thống nhất nội dung; A review |
| 08/12/2026 | Bổ sung hồ sơ hướng dẫn branch C, ba ZIP gốc và hai notebook còn thiếu; giữ nguyên nguồn lịch sử |

## Đính chính trạng thái hiện hành

- README baseline lịch sử ghi chờ B3 và test chung: A4 DEV và A5 exploratory 06/12 đã thực hiện ở nhánh A; C không có kết quả holdout thật. Xem `report/results/C_baseline/README_CURRENT.md`.
- S9 lịch sử ghi team approval PENDING: ánh xạ nhãn đã được nhóm thống nhất trong Protocol V4 theo xác nhận nhóm. Không sửa JSON S9 cũ.
- README S9.5 lịch sử ghi ZIP gốc lưu riêng: bản bàn giao này bổ sung `S9_5_QA_Evidence.zip` tại cùng thư mục; giữ nguyên README/manifest lịch sử.
- S7 README lịch sử: notebook và ZIP đầy đủ được bổ sung; giải nén ZIP để kiểm tra bốn tệp trung gian.
- B5 v5.4 có log smoke do B/D cung cấp; không đồng nhất với môi trường B v15 của S4 hoặc phiên bản sinh CSV lịch sử.
- SP2 đang được D review; commit tích hợp, QA bootstrap mới và reviewer authorization chưa xác nhận trong hồ sơ này.

Không backdate phê duyệt, không sửa source hash để vượt guard, không thay kết quả lịch sử bằng các lần chạy mới.
