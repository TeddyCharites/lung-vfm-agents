# TN2 – kiểm tra pipeline (viết tay, không thuộc bảng kết quả)

- Đối chứng dương (`eval/tn2_positive_control.py`): tràn dịch màng phổi, 20 ca nửa hiệu chỉnh (10 dương, 10 âm), một cặp
  câu mẫu của tác giả: **AUC 0.930**. Gợi ý pipeline không hỏng toàn bộ; **chưa** tách được ảnh hưởng của prompt (TN2 lấy
  trung bình 4 cặp), nhãn và giới hạn mô hình với tổn thương nhỏ. n nhỏ.
- Kiểm tra thủ công 2 ca (không lưu script): mảng voxel `valid` gốc sau slope/intercept theo metadata giống hệt
  `valid_fixed`.
- Đọc đối chiếu: tiền xử lý và cách tính tương đồng khớp code tác giả tại commit đã ghim.
- Tập 200 ca được cân bằng 50/50 theo nhãn: không suy ra PPV/NPV. Ngưỡng Youden gần như không có ý nghĩa
  (J trên nửa hiệu chỉnh khoảng 0.1), không dùng làm ngưỡng vận hành.
