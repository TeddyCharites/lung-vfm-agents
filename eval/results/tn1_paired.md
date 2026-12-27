# TN1 – chênh lệch theo cặp, tập test (phân tích bổ sung sau bảng chính)

- MedSAM2 trừ ngưỡng -500 HU, cùng nốt; 63 ca, 111 nốt ghép được; bootstrap 2000 lần theo bệnh nhân, seed 0.
- Mô hình và cấu hình: 0.6.11+sha256-b5e79231466a_r2_332f30d4+MedSAM2_latest.pt+sha256-c92743b99f00_s0.95_w-1350to150_m5_e2
- Kiểm tra khớp bảng chính: Dice MedSAM2 0.793, ngưỡng HU 0.750.
- Chỉ trên nốt bộ phát hiện tìm được; chưa loại trừ MedSAM2 đã huấn luyện trên LIDC.

| Chỉ số | Chênh lệch trung bình | KTC 95% |
|---|---|---|
| Dice (dương = MedSAM2 tốt hơn) | +0.043 | [+0.017, +0.067] |
| Sai số đường kính, mm (âm = MedSAM2 tốt hơn) | -0.63 | [-0.96, -0.26] |
