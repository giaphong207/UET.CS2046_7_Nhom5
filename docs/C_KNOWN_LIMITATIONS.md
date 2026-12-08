# Giới hạn nghiên cứu và khả năng tái lập

- BRFSS 2015 là dữ liệu khảo sát cắt ngang, chủ yếu tự báo cáo. Nhãn nhị phân không phải chẩn đoán độc lập, lớp 0 bao gồm tiền đái tháo đường. Không suy luận nhân quả hoặc dự báo nguy cơ mắc bệnh tương lai.
- Giữ vector trùng và xung đột nhãn trong pipeline chính. S7 giảm chồng lấn vector trong train-CV, không xác định định danh cá nhân, không chứng minh holdout độc lập hoặc tương đương thống kê. SD giữa 3 fold không phải CI 95%.
- Baseline/Xie/DT của C chỉ có CV/validation. X1–X5 là tái triển khai có điều chỉnh, không phải tái lập nguyên trạng nghiên cứu Xie trên BRFSS 2014.
- S4 và S8 là synthetic QA. S4 không tái lập toàn bộ runtime lịch sử; S8 không phải bootstrap của A5. Không sử dụng synthetic test metrics để báo cáo hiệu năng thật.
- S9 kiểm toán nhãn toàn dữ liệu nhưng không đánh giá mô hình. S9.5 kiểm chứng tổng hợp, không tái tính AP/AUC từ score gốc, không retrain, không chọn FINAL; mismatch code/lock lịch sử B chưa được giải quyết. Không đảm bảo byte-identical trên mọi môi trường.
- Bản ghi phiên bản thư viện S4 không phải dependency lock toàn phần; snapshot B tương thích phải được xác minh bằng hash. Thiếu runtime lịch sử không được tự bổ sung bằng phiên bản mới.
- Kết quả nhóm A5 06/12 là exploratory; ít nhất hai lần tiếp xúc holdout đã được ghi nhận. Reviewer authorization vẫn PENDING; không tái mở holdout, không dùng kết quả để chọn lại mô hình/ngưỡng. Bootstrap theo dòng có điều kiện trên model đã fit, không bao quát bất định tuning hoặc phụ thuộc vector.
- Không diễn giải LIME low fidelity thành giải thích đáng tin cậy, SHAP thành nhân quả hoặc phân tích subgroup thành chứng nhận fairness. XAI là mục tiêu bổ sung của nhóm, không phải thực nghiệm chính của C.
- QA nội bộ C và log smoke B/D không thay thế nghiệm thu độc lập; SP2/Protocol và commit tích hợp phải được nhóm xác nhận theo trạng thái thực tế.
