# TN1: phân đoạn và đo nốt trên LIDC ngoài LUNA16 (tập test)

- Mô hình: retinanet3d 0.6.11+sha256:b5e79231466a; medsam2 332f30d4+MedSAM2_latest.pt+sha256-c92743b99f00
- Số ca: 63; loại do hu_suspect: 0; loại do tiền xử lý từ chối: 2 (SafeError: Duplicate slice positions in the series (1 of 268 slices share a position with another slice; probably two images per position). (at readers.py:187) x1; SafeError: Duplicate slice positions in the series (1 of 310 slices share a position with another slice; probably two images per position). (at readers.py:187) x1); seed chia tập: 0
- Patch RetinaNet thực dùng: 384x384x160; hộp không có mask MedSAM2: 0; ca thiếu hoặc nghi ngờ mask thùy (không tính vào bảng mức tin cậy): 8
- Nốt chuẩn (>= 3 bác sĩ, >= 3 mm): 128; ghép được với hộp: 111; số hộp (điểm >= 0.95): 153
- Ngưỡng HU chọn trên validation trong [-700, -600, -500, -400, -300, -200]; cửa sổ MedSAM2: (-1350.0, 150.0)
- Mask MedSAM2 rỗng trên nốt ghép được: 0 (tính Dice 0)
- Dice và sai số chỉ tính trên nốt mà bộ phát hiện tìm được.
- Hạn chế: chưa loại trừ MedSAM2 đã huấn luyện trên LIDC; hộp trúng nốt dưới 3 bác sĩ được tính là sai; mức tin cậy chưa có đối chiếu CT-CLIP nên không có mức "high" (cùng quy tắc với Verifier).
- Dòng đồng thuận là Dice giữa TỪNG CẶP bác sĩ, còn các phương pháp được so với mask đồng thuận >= 3 người: hai đích khác nhau, đây là tham chiếu chứ không phải trần, không kết luận mô hình bằng hay hơn bác sĩ.
- Ngưỡng điểm 0.95 nằm ở đỉnh lưới 0.05-0.95; phần lớn ca là lát dày (xem docs/design.md). Ghi chú diễn giải thêm sau khi chạy, số không đổi; ngưỡng khóa ở commit acd9142.

| Phương pháp | Dice (TB ± ĐLC) [95% CI] | Sai số đường kính TB, mm [95% CI] |
|---|---|---|
| Hộp RetinaNet | 0.436 ± 0.106 [0.414, 0.458] | 1.47 ± 1.15 [1.24, 1.68] |
| Ngưỡng -500 HU | 0.750 ± 0.129 [0.725, 0.774] | 1.70 ± 1.50 [1.43, 1.96] |
| MedSAM2 | 0.793 ± 0.121 [0.769, 0.817] | 1.07 ± 1.36 [0.85, 1.38] |
| Đồng thuận từng cặp bác sĩ (tham chiếu) | 0.788 | 1.24 |

| Mức tin cậy | Precision |
|---|---|
| high | n/a (0) |
| medium | 0.69 (93/135; 95% CI 0.61-0.76) |
| low | 0.50 (1/2; 95% CI 0.09-0.91) |
