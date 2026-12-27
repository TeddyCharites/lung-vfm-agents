# FROC kiểm tra pipeline: RetinaNet trên LUNA16 subset0

**KIỂM TRA PIPELINE, không phải kết quả đánh giá độc lập: bundle được huấn luyện và chọn mô hình trên LUNA16.**

- Mô hình: retinanet3d 0.6.11+sha256:b5e79231466a
- Ngày lập bảng: 2026-12-27; commit: fabe29c; INFERENCE_REVISION 2; MONAI 1.6.2; torch 2.8.0+cu128
- Số ca: 89; số nốt: 112; seed: không dùng (suy luận tất định về dữ liệu)
- Patch thực dùng: 384x384x160 (89 ca); patch trong config bundle: 512x512x192
- VRAM tối đa: 4970 MB; thời gian trung bình: 32.4 s/ca
- Ghép nốt và loại trừ: theo noduleCADEvaluationLUNA16.py và annotations_excluded.csv (gói evaluationScript.zip của LUNA16, Zenodo 3723295)

| Dương tính giả / ca | 0.125 | 0.25 | 0.5 | 1 | 2 | 4 | 8 | CPM |
|---|---|---|---|---|---|---|---|---|
| Độ nhạy | 0.795 | 0.866 | 0.893 | 0.929 | 0.946 | 0.964 | 1.000 | 0.913 |
