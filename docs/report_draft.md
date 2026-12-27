# Bản nháp: Phương pháp và Kết quả

> Bản nháp do AI soạn, sinh viên cần đọc, kiểm và viết lại bằng lời của mình. Số **kết quả** chỉ lấy từ
> `eval/results/`; chỗ chưa có ghi **[chờ kết quả]**. Tham số phương pháp lấy từ `configs/` và mã nguồn.

## 1. Phương pháp

### 1.1. Kiến trúc

Hệ gồm các tác tử điều phối bằng LangGraph: giám sát → điều phối ảnh → kiểm chứng (Verifier) → tra cứu hướng dẫn →
viết báo cáo ↔ phản biện (Critic) → bác sĩ duyệt. Mô hình ảnh được gọi như công cụ qua MCP. LLM không nhận ảnh,
không nhận đường dẫn file và không tự đặt hộp prompt.

Ba biện pháp chống bịa số liệu: Writer chỉ viết placeholder; code điền giá trị từ kết quả công cụ; Critic kiểm số,
đơn vị, vị trí theo nốt, mục bắt buộc, cờ, trích dẫn và câu khẳng định chẩn đoán. Công cụ thiếu trọng số trả
`model_unavailable` với danh sách rỗng.

### 1.2. Tiền xử lý

Ảnh giữ spacing gốc, hướng LPS, đơn vị HU; giá trị dưới -1024 HU được kẹp về -1024. Phổi và thùy lấy từ lungmask.
Ca nghi sai thang HU (`hu_suspect`) bị loại khỏi mọi thí nghiệm. DICOM được ẩn danh khi nhận.

### 1.3. Phát hiện và phân đoạn nốt (TN1)

RetinaNet 3D (bundle MONAI) đề xuất hộp; MedSAM2 phân đoạn theo hộp. So với hai cách đơn giản: lấy chính hộp làm
mask, và ngưỡng HU trong hộp. Nhãn chuẩn là LIDC-IDRI ngoài LUNA16, nốt được ít nhất 3 bác sĩ khoanh. Ngưỡng điểm
bộ phát hiện (theo F1), ngưỡng HU và ngưỡng Verifier chỉ chọn trên tập validation; tập test chạy một lần.

Sau khi xem kết quả TN2, CT-CLIP bị bỏ khỏi việc đối chiếu nốt trong Verifier (thay đổi sau khi thấy kết quả). Nốt
còn nguồn đối chiếu độc lập là luật HU và hình thái (thêm sau khi đã xem kết quả TN1 test).

### 1.4. Sàng lọc zero-shot (TN2)

CT-CLIP chấm cặp câu có/không cho từng bất thường trên CT-RATE validation. Chia đôi theo bệnh nhân: một nửa chọn
ngưỡng (Youden), nửa kia tính AUC, độ nhạy, độ đặc hiệu.

### 1.5. Xơ phổi với ít nhãn (TN3)

20 ca OSIC chia 10 huấn luyện / 10 test theo bệnh nhân trước khi gán nhãn. Ba cách: MedSAM2 với hộp sinh từ luật
HU (zero-shot); bộ trích đặc trưng CT-FM đóng băng cộng đầu dò nhỏ (k = 5, 10); nnU-Net
(k = 10). Chỉ số tính trên các lát đã gán tay.

### 1.6. Tra cứu hướng dẫn (RAG)

Lung-RADS v2026, Fleischner 2017 và hướng dẫn IPF 2022; chia đoạn 300–600 token, chồng lấp 12%; BM25 và vector
(bge-m3), gộp bằng RRF (k = 60), xếp lại bằng bge-reranker-v2-m3. Trích dẫn gồm tài liệu, mục, trang.

### 1.7. Đánh giá kiến trúc tác tử (TN5)

Code cấy lỗi có seed vào bản nháp đầu (số sai, tráo số giữa hai nốt, sai đơn vị, xóa mục) và giữa hai bước công cụ
(bỏ một nốt đã phát hiện). So bốn cấu hình: một tác tử (A1), đa tác tử (AM), bỏ Verifier (AM−V), bỏ Critic (AM−C).
Lỗi được tính là bắt được khi có lỗi Critic hoặc cờ chỉ đúng lỗi, hoặc bản nháp cuối không còn lỗi.

## 2. Kết quả

### 2.1. Kiểm tra pipeline phát hiện nốt (không phải đánh giá)

Trên 89 ca LUNA16 subset0 (112 nốt), CPM = 0.913. Bộ trọng số được huấn luyện trên LUNA16 nên con số này **chỉ cho
thấy pipeline chạy đúng**, không phản ánh khả năng phát hiện trên dữ liệu mới.

### 2.2. TN1 – phân đoạn và đo nốt

Chọn trên validation (29 ca, 63 nốt chuẩn): ngưỡng điểm 0.95, ngưỡng HU -500; ngưỡng Verifier giữ mặc định.

**Tập test** (chạy một lần; 63 ca, 2 ca bị tiền xử lý từ chối vì trùng lát; 128 nốt chuẩn, ghép được 111 với hộp;
**kết quả sơ bộ**, sinh viên đã duyệt ngày 28/12/2026):

| Phương pháp | Dice (TB ± ĐLC) [95% CI] | Sai số đường kính TB, mm [95% CI] |
|---|---|---|
| Hộp RetinaNet | 0.436 ± 0.106 [0.414, 0.458] | 1.47 ± 1.15 [1.24, 1.68] |
| Ngưỡng -500 HU | 0.750 ± 0.129 [0.725, 0.774] | 1.70 ± 1.50 [1.43, 1.96] |
| MedSAM2 | 0.793 ± 0.121 [0.769, 0.817] | 1.07 ± 1.36 [0.85, 1.38] |
| Đồng thuận từng cặp bác sĩ (tham chiếu) | 0.788 | 1.24 |

Cách đọc bảng:

- **Chưa loại trừ MedSAM2 đã huấn luyện trên LIDC-IDRI.** Nếu có chồng lấn thì đây không phải đánh giá độc lập, kể cả
  phép so với ngưỡng HU.
- Dòng bác sĩ so từng cặp người khoanh với nhau, còn các phương pháp so với mask đồng thuận ≥ 3 người. Hai đích khác
  nhau, nên **không** kết luận được mô hình bằng hay hơn bác sĩ.
- Dice và sai số chỉ tính trên nốt bộ phát hiện tìm được (111/128). Ngưỡng điểm 0.95 nằm ở đỉnh lưới chọn, đánh đổi
  độ nhạy lấy F1; bộ phát hiện bỏ sót 17 nốt trên test.
- Hộp chữ nhật có Dice thấp chủ yếu do hình dạng; với hộp, sai số đường kính có ý nghĩa hơn.
- Phần lớn ca là lát dày, nên chưa suy ra được cho CT lát mỏng.

Chênh lệch theo cặp trên cùng 111 nốt (phân tích bổ sung sau bảng chính, `eval/results/tn1_paired.md`): MedSAM2 trừ
ngưỡng HU là +0.043 Dice (95% CI +0.017 đến +0.067) và -0.63 mm sai số đường kính (-0.96 đến -0.26).

Precision theo mức tin cậy ở bảng TN1 gốc (chỉ kiểm nhất quán mask–hộp và thùy): trung bình 0.69 (93/135; 95% CI
0.61–0.76), thấp 0.50 (1/2; 0.09–0.91), không có mức cao. Bảng này bỏ 8 ca thiếu hoặc nghi ngờ mask thùy; hộp trúng
nốt dưới 3 bác sĩ khoanh bị tính là sai.

Sau đó thêm luật HU và hình thái (khối > -500 HU tại hộp: độ lấp đầy, độ dài, phần ra ngoài hộp). Luật được thêm
**sau khi đã xem kết quả TN1 test**. Ngưỡng chọn chỉ trên 73 phát hiện validation nên kém chắc chắn; trên validation
luật bắt 18/22 phát hiện sai nhưng gắn cờ oan 24/51 phát hiện đúng. Trên test, chạy một lần
(`eval/results/tn1_levels.md`):

| Mức tin cậy | Precision | 95% CI |
|---|---|---|
| Cao | 0.73 (35/48) | 0.59–0.83 |
| Trung bình | 0.79 (52/66) | 0.67–0.87 |
| Thấp | 0.30 (7/23) | 0.16–0.51 |

Cao trừ trung bình là -0.059 (95% CI -0.198 đến +0.060): **mức "cao" không có precision tốt hơn mức "trung bình"**,
nên Verifier chưa đạt tiêu chí của RQ4 (precision giảm dần từ cao xuống thấp). Mức "thấp" có precision thấp hơn hai
mức kia là quan sát mô tả, không phải so sánh định trước.

### 2.3. TN2 – CT-CLIP

200 ca CT-RATE validation, chia đôi; chỉ số trên nửa test 100 ca (**kết quả âm tính**, sinh viên đã duyệt ngày 28/12/2026, giữ nguyên số):

| Bất thường | Số ca (dương) | AUC (KTC 95%) | Độ nhạy | Độ đặc hiệu |
|---|---|---|---|---|
| Nốt phổi | 100 (50) | 0.446 (0.336–0.559) | 0.420 | 0.500 |
| Xơ phổi | 100 (50) | 0.638 (0.534–0.752) | 0.560 | 0.640 |

Trên 100 ca test, CT-CLIP zero-shot **không hơn ngẫu nhiên** với nốt phổi. Với xơ, AUC test là 0.638 nhưng **không lặp
lại ở nửa hiệu chỉnh** (0.484; cả 200 ca 0.562), nên chưa kết luận được là có tín hiệu. Điểm số cũng không đặc hiệu: điểm
"nốt" phân biệt nhãn xơ tốt hơn chính điểm "xơ" (`eval/results/tn2_extra.md`, phân tích bổ sung).

Đối chứng dương (tràn dịch màng phổi, 20 ca, AUC 0.930) gợi ý pipeline không hỏng toàn bộ, nhưng chưa tách được ảnh hưởng
của prompt, nhãn (sinh bởi bộ phân loại đọc báo cáo) và giới hạn của mô hình. Tập 200 ca được cân bằng 50/50 nên không
phản ánh tỉ lệ thật; ngưỡng Youden ở đây không dùng làm ngưỡng vận hành.

### 2.4. TN3 – xơ phổi

[chờ kết quả] (cần nhãn gán tay).

### 2.5. Tra cứu hướng dẫn

30 câu có đáp án (đáp án do AI soạn và một lượt AI khác đối chiếu; **sinh viên chưa tự kiểm tra**).

| Cấu hình | Top-1 đúng | Top-3 đúng | Recall@3 (tài liệu+trang) | MRR |
|---|---|---|---|---|
| vector | 0.43 | 0.53 | 0.90 | 0.492 |
| bm25 | 0.33 | 0.50 | 0.63 | 0.417 |
| rrf | 0.47 | 0.57 | 0.80 | 0.514 |
| rrf_rerank | 0.50 | 0.67 | 0.93 | 0.584 |

Cấu hình có xếp lại cao nhất ở cả bốn chỉ số. Khoảng tin cậy 95% của các cấu hình chồng nhau (n = 30), nên chưa kết
luận được cấu hình nào hơn hẳn.

### 2.6. TN5 – kiến trúc tác tử

[chờ kết quả] (mới chạy thử với LLM giả; tỉ lệ ở lần thử suy ra từ code nên không đưa vào báo cáo).

## 3. Hạn chế

- Chưa loại trừ việc MedSAM2 đã được huấn luyện trên LIDC-IDRI.
- Dice và sai số đường kính ở TN1 chỉ tính trên nốt bộ phát hiện tìm được.
- Nhãn CT-RATE do bộ phân loại đọc báo cáo sinh ra.
- Nhãn xơ phổi do sinh viên gán, không phải bác sĩ.
- Công cụ nghiên cứu, không dùng để chẩn đoán.
