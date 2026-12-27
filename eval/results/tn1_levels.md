# TN1 – precision theo mức tin cậy với luật HU và hình thái, tập test

- Phân tích bổ sung: luật được thêm SAU khi đã xem kết quả TN1 test; chạy test một lần.
- Ngưỡng khóa trên validation (29 ca, 51 đúng / 22 sai; kém chắc chắn): lấp đầy >= 0.15, độ dài <= 2.0, ngoài hộp <= 0.7; highest Youden index on validation.
- 63 ca, 137 phát hiện (bỏ ca thiếu hoặc nghi ngờ mask thùy, như bảng trong tn1.md); đúng = ghép được nốt chuẩn và Dice >= 0.5.
- Mô hình và cấu hình: 0.6.11+sha256-b5e79231466a_r2_332f30d4+MedSAM2_latest.pt+sha256-c92743b99f00_s0.95_w-1350to150_m5_e2

| Mức tin cậy | Precision [95% CI Wilson] |
|---|---|
| high | 0.73 (35/48; 95% CI 0.59-0.83) |
| medium | 0.79 (52/66; 95% CI 0.67-0.87) |
| low | 0.30 (7/23; 95% CI 0.16-0.51) |

Cao trừ trung bình: -0.059, KTC 95% [-0.198, +0.060] (bootstrap theo bệnh nhân, 2000 mẫu có đủ hai mức, seed 0). KHÔNG cho thấy mức cao có precision tốt hơn mức trung bình.
