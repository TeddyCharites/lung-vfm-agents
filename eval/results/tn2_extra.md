# TN2 – phân tích bổ sung (tính sau bảng test, không tinh chỉnh gì)

- Mô hình, prompt, tiền xử lý: a2a155c6+CT-CLIP_v2.pt+sha256-75eeb75a49c5_pcab960ee_r1

| Tập | Điểm của | Nhãn | Số ca | AUC (KTC 95%) |
|---|---|---|---|---|
| nửa hiệu chỉnh | nodule | nodule | 100 | 0.496 (0.378-0.609) |
| nửa hiệu chỉnh | nodule | fibrosis | 100 | 0.575 (0.454-0.690) |
| nửa hiệu chỉnh | fibrosis | nodule | 100 | 0.499 (0.379-0.612) |
| nửa hiệu chỉnh | fibrosis | fibrosis | 100 | 0.484 (0.370-0.599) |
| nửa test | nodule | nodule | 100 | 0.446 (0.336-0.559) |
| nửa test | nodule | fibrosis | 100 | 0.744 (0.645-0.838) |
| nửa test | fibrosis | nodule | 100 | 0.372 (0.264-0.489) |
| nửa test | fibrosis | fibrosis | 100 | 0.638 (0.534-0.752) |
| cả hai nửa | nodule | nodule | 200 | 0.474 (0.394-0.555) |
| cả hai nửa | nodule | fibrosis | 200 | 0.653 (0.581-0.728) |
| cả hai nửa | fibrosis | nodule | 200 | 0.443 (0.363-0.526) |
| cả hai nửa | fibrosis | fibrosis | 200 | 0.562 (0.483-0.646) |
