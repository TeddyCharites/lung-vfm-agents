# TN1: phân đoạn và đo nốt trên LIDC ngoài LUNA16 (tập val)

- Mô hình: retinanet3d 0.6.11+sha256:b5e79231466a; medsam2 332f30d4+MedSAM2_latest.pt+sha256-c92743b99f00
- Số ca: 29; loại do hu_suspect: 0; loại do tiền xử lý từ chối: 1 (SafeError: Duplicate slice positions in the series (1 of 448 slices share a position with another slice; probably two images per position). (at readers.py:187) x1); seed chia tập: 0
- Patch RetinaNet thực dùng: 384x384x160; hộp không có mask MedSAM2: 0; ca thiếu hoặc nghi ngờ mask thùy (không tính vào bảng mức tin cậy): 3
- Nốt chuẩn (>= 3 bác sĩ, >= 3 mm): 63; ghép được với hộp: 52; số hộp (điểm >= 0.95): 73
- Ngưỡng HU chọn trên validation trong [-700, -600, -500, -400, -300, -200]; cửa sổ MedSAM2: (-1350.0, 150.0)
- Mask MedSAM2 rỗng trên nốt ghép được: 0 (tính Dice 0)
- Dice và sai số chỉ tính trên nốt mà bộ phát hiện tìm được.
- Hạn chế: chưa loại trừ MedSAM2 đã huấn luyện trên LIDC; hộp trúng nốt dưới 3 bác sĩ được tính là sai; mức tin cậy chưa có đối chiếu CT-CLIP nên không có mức "high" (cùng quy tắc với Verifier).
- Dòng đồng thuận là Dice giữa TỪNG CẶP bác sĩ, còn các phương pháp được so với mask đồng thuận >= 3 người: hai đích khác nhau, đây là tham chiếu chứ không phải trần, không kết luận mô hình bằng hay hơn bác sĩ.
- Ngưỡng điểm 0.95 nằm ở đỉnh lưới 0.05-0.95; phần lớn ca là lát dày (xem docs/design.md). Ghi chú diễn giải thêm sau khi chạy, số không đổi; ngưỡng khóa ở commit acd9142.

| Phương pháp | Dice (TB ± ĐLC) [95% CI] | Sai số đường kính TB, mm [95% CI] |
|---|---|---|
| Hộp RetinaNet | 0.411 ± 0.112 [0.374, 0.452] | 1.37 ± 0.75 [1.20, 1.57] |
| Ngưỡng -500 HU | 0.780 ± 0.112 [0.746, 0.809] | 1.54 ± 1.87 [1.01, 2.27] |
| MedSAM2 | 0.805 ± 0.113 [0.771, 0.843] | 0.93 ± 0.80 [0.73, 1.16] |
| Đồng thuận từng cặp bác sĩ (tham chiếu) | 0.782 | 1.30 |

| Mức tin cậy | Precision |
|---|---|
| high | n/a (0) |
| medium | 0.73 (45/62; 95% CI 0.60-0.82) |
| low | n/a (0) |
