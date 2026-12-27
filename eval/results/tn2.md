# TN2: sàng lọc zero-shot bằng CT-CLIP trên CT-RATE validation

- Mô hình, prompt, tiền xử lý: a2a155c6+CT-CLIP_v2.pt+sha256-75eeb75a49c5_pcab960ee_r1
- Ngày: 2026-12-27; seed chia nửa: 0; số ca: 200 (không chấm được: 0)
- Thứ tự trục của ảnh đã đọc: LPS; VRAM tối đa: 3302 MB
- Ngưỡng chọn trên một nửa (chỉ số Youden), mọi chỉ số dưới đây tính trên nửa còn lại.
- Nhãn do bộ phân loại đọc báo cáo sinh ra, không phải bác sĩ đọc ảnh.
- Dữ liệu CT-RATE và mô hình CT-CLIP: Hamamci et al., giấy phép CC BY-NC-SA 4.0.

| Bất thường | Số ca (dương) | AUC (KTC 95%) | Ngưỡng | Độ nhạy | Độ đặc hiệu |
|---|---|---|---|---|---|
| lung_nodule | 100 (50) | 0.446 (0.336-0.559) | 0.481 | 0.420 | 0.500 |
| pulmonary_fibrosis | 100 (50) | 0.638 (0.534-0.752) | 0.379 | 0.560 | 0.640 |

## Kiểm tra pipeline (thêm sau khi có bảng trên, không đổi số nào)

- Đối chứng dương: tràn dịch màng phổi, 20 ca thuộc nửa hiệu chỉnh (10 dương, 10 âm, seed 0), một cặp câu mẫu của tác giả:
  **AUC 0.930**. Không thuộc TN2, chỉ để xác nhận ảnh được đọc đúng.
- Mảng voxel của `valid` gốc (sau slope/intercept theo metadata) và `valid_fixed` giống hệt nhau (2 ca); tiền xử lý
  và cách tính tương đồng khớp code tác giả tại commit đã ghim.
- AUC nốt không hơn ngẫu nhiên (KTC chứa 0.5): với bộ prompt và nhãn này, xác suất nốt của CT-CLIP không dùng được
  để đối chiếu với bộ phát hiện.
