# docs/design.md — Thiết kế hệ thống lung-vfm-agents

> Trích từ báo cáo `Bao_cao_NCKH_VFM_da_tac_tu_CT_phoi.docx` (Chương 3–5 và Phụ lục), dùng cho Claude Code.
> Đây là nguồn thiết kế chính. Khi thiết kế thay đổi, sửa file này trước, sau đó cập nhật báo cáo Word.

## Tóm tắt đề tài

- **Đề tài:** Nghiên cứu mô hình đa tác tử kết hợp Vision Foundation Models trong phân tích hình ảnh CT phổi.
- **Bài toán:** nốt phổi (phát hiện, phân đoạn, đo) và xơ phổi (phát hiện, phân đoạn, % thể tích).
- **VFM:** MedSAM2 (phân đoạn theo prompt hộp), CT-CLIP (zero-shot), bộ trích đặc trưng 3D + đầu dò few-shot. VISTA3D (tách thùy) là hướng phát triển.
- **Baseline:** RetinaNet 3D (MONAI bundle `lung_nodule_ct_detection`), nnU-Net v2, lungmask.
- **Tác tử (LangGraph):** supervisor → vision_orchestrator → verifier → guideline → writer ⇄ critic → human_review.
- **Câu hỏi nghiên cứu:** RQ1 VFM vs chuyên biệt; RQ2 hiệu quả khi ít nhãn (k=5,10); RQ3 đa tác tử vs một tác tử (bắt lỗi cấy vào); RQ4 độ chắc chắn của Verifier có dự báo đúng/sai không (precision theo mức).
- **Thí nghiệm:** TN1 nốt (LIDC-IDRI ngoài LUNA16), TN2 CT-CLIP (CT-RATE validation), TN3 xơ (OSIC, k=5/10), TN5 cấy lỗi vào hệ tác tử (kèm đo hiệu năng).
- **Thời gian:** 6 tuần.

# CHƯƠNG 3. PHÂN TÍCH YÊU CẦU HỆ THỐNG

## 3.1. Mô tả bài toán

**Đầu vào:** một ca CT ngực 3D dạng DICOM hoặc NIfTI. Với chức năng tra cứu, đầu vào bổ sung là các văn bản hướng dẫn lâm sàng dạng PDF.

**Đầu ra cho mỗi ca:** (1) danh sách nốt phổi với vị trí, thùy, đường kính, thể tích, mật độ trung bình; (2) phần trăm thể tích phổi bị xơ, toàn phổi và theo thùy; (3) ảnh có lớp phủ kết quả; (4) danh sách cờ không chắc chắn; (5) báo cáo nháp có khuyến nghị và trích dẫn, chờ bác sĩ duyệt.

**Đầu ra của nghiên cứu:** các bảng và biểu đồ so sánh trả lời bốn câu hỏi nghiên cứu.

## 3.2. Tác nhân

| **Tác nhân**         | **Vai trò**                      | **Quyền chính**                                  |
|----------------------|----------------------------------|--------------------------------------------------|
| Nhà nghiên cứu       | Chạy thí nghiệm, so sánh mô hình | Chọn cấu hình, chạy bộ đánh giá, xem kết quả     |
| Bác sĩ (người duyệt) | Duyệt kết quả và báo cáo         | Xem ảnh có lớp phủ, xem cờ, sửa và duyệt báo cáo |
| Quản trị viên        | Vận hành hệ thống                | Quản lý mô hình, kho hướng dẫn, nhật ký          |

## 3.3. Yêu cầu chức năng

**Bảng 3.1. Yêu cầu chức năng**

| **Mã** | **Yêu cầu**                                                                         | **Ưu tiên** |
|--------|-------------------------------------------------------------------------------------|-------------|
| FR-01  | Tải ca CT (DICOM/NIfTI/MHD), ẩn danh DICOM trước khi lưu                            | Bắt buộc    |
| FR-02  | Tiền xử lý: resample, cửa sổ HU, tách phổi và thùy                                  | Bắt buộc    |
| FR-03  | Sàng lọc zero-shot bằng CT-CLIP: xác suất có nốt, có xơ                             | Bắt buộc    |
| FR-04  | Nốt phổi: RetinaNet đề xuất hộp → MedSAM2 phân đoạn → đo đường kính, thể tích, thùy | Bắt buộc    |
| FR-05  | Xơ phổi: phân đoạn bằng VFM (zero-shot hoặc few-shot) → % xơ toàn phổi và theo thùy | Bắt buộc    |
| FR-06  | Chạy baseline chuyên biệt cho cùng ca để so sánh                                    | Bắt buộc    |
| FR-07  | Verifier so khớp kết quả giữa các mô hình, gắn độ chắc chắn và cờ                   | Bắt buộc    |
| FR-08  | Tra cứu hướng dẫn lâm sàng và trích dẫn nguồn                                       | Bắt buộc    |
| FR-09  | Soạn báo cáo nháp; Critic kiểm tra; bác sĩ duyệt                                    | Bắt buộc    |
| FR-10  | Chọn cấu hình chạy (VFM / baseline / kết hợp; một hay nhiều tác tử)                 | Bắt buộc    |
| FR-11  | Chế độ demo đọc kết quả tính sẵn, không cần GPU                                     | Bắt buộc    |
| FR-12  | Hỏi đáp về ca đang xem                                                              | Nên có      |
| FR-13  | Xuất báo cáo PDF đã duyệt                                                           | Nên có      |

## 3.4. Yêu cầu phi chức năng

**Bảng 3.2. Yêu cầu phi chức năng**

| **Mã** | **Yêu cầu**                                                            | **Chỉ tiêu**          |
|--------|------------------------------------------------------------------------|-----------------------|
| NFR-01 | Mọi con số trong báo cáo đến từ đầu ra công cụ                         | 100% trên bộ đánh giá |
| NFR-02 | Ghi rõ mô hình và phiên bản tạo ra mỗi kết quả                         | Bắt buộc              |
| NFR-03 | Không có mô hình thì trả trạng thái không có kết quả, không trả số giả | Bắt buộc              |
| NFR-04 | Chạy được trên GPU 8 GB; mô hình vượt bộ nhớ chạy trên cloud           | Bắt buộc              |
| NFR-05 | Tái lập: cố định seed, phiên bản dữ liệu, mô hình, prompt              | Bắt buộc              |
| NFR-06 | Thêm VFM mới bằng cách thêm một công cụ MCP                            | Bắt buộc              |
| NFR-07 | Thời gian xử lý một ca trên GPU 24 GB                                  | ≤ \[10\] phút         |
| NFR-08 | Ghi nhật ký mọi lời gọi LLM và công cụ                                 | Bắt buộc              |

## 3.5. Các ca sử dụng chính

### UC-01. Phân tích một ca CT mới

1.  Người dùng tải ca CT lên giao diện.

2.  Hệ thống ẩn danh, chuyển định dạng và tiền xử lý.

3.  Supervisor khởi tạo luồng phân tích đầy đủ theo cấu hình đã chọn.

4.  Vision Orchestrator chạy sàng lọc, phân tích nốt và xơ; Verifier hợp nhất kết quả và gắn cờ.

5.  Guideline tra cứu khuyến nghị; Writer soạn báo cáo; Critic kiểm tra.

6.  Hệ thống dừng ở bước chờ duyệt; bác sĩ xem ảnh, cờ và báo cáo, sửa nếu cần rồi duyệt.

### UC-02. Chạy thí nghiệm so sánh

1.  Nhà nghiên cứu chọn bộ ca, cấu hình mô hình và cấu hình tác tử.

2.  Hệ thống chạy hàng loạt, lưu kết quả từng mô hình và từng ca.

3.  Bộ đánh giá tính chỉ số và xuất bảng, biểu đồ.

### UC-03. Hỏi đáp về ca

Người dùng đặt câu hỏi như “nốt lớn nhất nằm ở đâu?”. Supervisor trả lời chỉ dựa trên kết quả đã lưu và hướng dẫn đã tra cứu; nếu không có dữ liệu thì nói rõ là không có.

### UC-04. Trình diễn khi không có GPU

Ở chế độ demo, giao diện đọc kết quả đã tính sẵn của các ca mẫu (mask, JSON, báo cáo, ảnh lớp phủ) và hiển thị như khi chạy thật, phục vụ thuyết trình trên laptop.

# CHƯƠNG 4. THIẾT KẾ HỆ THỐNG

## 4.1. Kiến trúc tổng thể

Hệ thống gồm bốn tầng: giao diện và dịch vụ; đa tác tử (LangGraph); công cụ gồm VFM, baseline chuyên biệt và RAG, tất cả gọi qua MCP; và dữ liệu. Tầng công cụ có **hai nhóm song song**, VFM và baseline, để vừa kết hợp vừa so sánh được.

<img src="media/574e91e9c325e34340eb68fa104e3aef74248689.png" style="width:5.625in;height:4in" />

```mermaid
flowchart TB
  UI["Gradio + FastAPI + ẩn danh DICOM"] --> SUP[supervisor]
  SUP --> VO["vision_orchestrator"] --> VER["verifier"] --> GL[guideline] --> WR[writer] --> CR[critic]
  CR -- "có lỗi và revision < 2" --> WR
  CR -- "đạt hoặc revision = 2" --> HR["human_review (interrupt)"] --> END_((END))
  VO -. MCP .-> MS[MedSAM2] & CC[CT-CLIP] & FS["Trích đặc trưng + đầu dò few-shot"]
  VO -. MCP .-> PP["preprocess + lungmask"] & RN["RetinaNet 3D (MONAI)"] & NN["nnU-Net"]
  GL -. MCP .-> RAG[Hybrid RAG]
```

*Hình 4.1. Kiến trúc hệ đa tác tử điều phối Vision Foundation Models*

**Nguyên tắc thiết kế:**

- **VFM và baseline là công cụ ngang hàng.** Tác tử không gắn chặt với mô hình nào; cấu hình thí nghiệm quyết định dùng nhóm nào.

- **Prompt cho VFM do code tạo, LLM chỉ chọn chiến lược.** Ví dụ hộp prompt cho MedSAM2 lấy từ bộ phát hiện, LLM không tự đặt tọa độ.

- **Số liệu chỉ đến từ công cụ.** LLM không ước lượng kích thước hay phần trăm xơ.

- **Mỗi phát hiện có độ chắc chắn** do Verifier tính từ các nguồn đối chiếu độc lập và các kiểm tra nhất quán (mục 4.2.3).

- **Bác sĩ là bước cuối bắt buộc.**

## 4.2. Thiết kế các tác tử

**Bảng 4.1. Thiết kế các tác tử**

| **Tác tử**          | **Vai trò**                                               | **Đầu vào**                | **Đầu ra**                           | **Công cụ**        |
|---------------------|-----------------------------------------------------------|----------------------------|--------------------------------------|--------------------|
| Supervisor          | Nhận yêu cầu, chọn luồng, giao việc                       | Ca chụp, cấu hình          | Kế hoạch, trạng thái                 | —                  |
| Vision Orchestrator | Chọn VFM và baseline, tạo prompt, chạy chuỗi công cụ      | Mã ca, kết quả sàng lọc    | JSON của từng mô hình                | Các công cụ vision |
| Verifier            | So khớp kết quả giữa mô hình, tính đồng thuận, gắn cờ     | JSON các mô hình           | Phát hiện hợp nhất, độ chắc chắn, cờ | compare_findings   |
| Guideline           | Đối chiếu phát hiện với hướng dẫn                         | Phát hiện hợp nhất         | Khuyến nghị kèm trích dẫn            | search_guidelines  |
| Writer              | Soạn báo cáo; số liệu chèn qua placeholder                | Phát hiện, khuyến nghị, cờ | Báo cáo nháp                         | —                  |
| Critic              | Kiểm tra số liệu bằng code; trích dẫn và ngôn từ bằng LLM | Báo cáo, JSON              | Đạt hoặc danh sách lỗi               | Bộ kiểm tra        |

### 4.2.1. Supervisor

Supervisor đọc loại yêu cầu (phân tích đầy đủ, hỏi đáp, thí nghiệm) và cấu hình chạy, từ đó quyết định chuỗi tác tử cần gọi. Với hỏi đáp, Supervisor trả lời trực tiếp từ kết quả đã lưu mà không chạy lại mô hình ảnh.

### 4.2.2. Vision Orchestrator

Vision Orchestrator thực hiện ba bước: gọi CT-CLIP để sàng lọc; với nốt phổi, gọi RetinaNet lấy hộp rồi gọi MedSAM2 cho từng hộp; với xơ phổi, gọi phương án phân đoạn đã cấu hình. LLM chỉ quyết định thứ tự và việc có chạy một nhánh hay không (ví dụ bỏ qua nhánh xơ nếu cấu hình không yêu cầu); tọa độ prompt và tham số mô hình do code tạo.

### 4.2.3. Verifier

Verifier là tác tử đặc trưng của đề tài. Đầu vào là đầu ra của tất cả mô hình cho cùng ca; đầu ra là danh sách phát hiện đã hợp nhất, mỗi phát hiện có độ chắc chắn (cao, trung bình, thấp) và các cờ. Phần lớn logic của Verifier là quy tắc tính bằng code (Bảng 4.2); LLM chỉ diễn giải các cờ thành câu mô tả cho bác sĩ.

**Thay đổi ngày 28/12/2026, sau khi xem kết quả TN2.** CT-CLIP bị bỏ khỏi việc đối chiếu nốt: trên nửa test của CT-RATE, AUC cho nốt phổi là 0,446 (KTC 95% 0,336–0,559), không hơn đoán ngẫu nhiên. Đây là quyết định sau khi đã thấy kết quả, không phải thiết kế định trước, và phải ghi như vậy trong báo cáo. CT-CLIP vẫn chạy và được đánh giá ở TN2. Nguồn đối chiếu độc lập còn lại cho nốt là luật HU và hình thái dưới đây.

Khi bác sĩ duyệt, bản duyệt bắt buộc còn dòng “cần bác sĩ duyệt” (và nhãn “DỮ LIỆU MÔ PHỎNG” nếu có), nếu thiếu (hoặc thiếu mục bắt buộc) thì từ chối duyệt; cờ bị bỏ được ghi lại. Câu khẳng định chẩn đoán do AI soạn mà còn nguyên văn trong bản cuối cũng làm việc duyệt bị từ chối.

Khi đầu vào đến từ công cụ giả lập (status = stub), Verifier vẫn chạy các quy tắc để gắn cờ nhưng ghi độ chắc chắn là “chưa đánh giá” (not_assessed), vì đồng thuận giữa các stub không phản ánh độ tin cậy.

**Phân biệt kiểm nhất quán và xác minh.** MedSAM2 nhận hộp prompt từ RetinaNet, nên mask khớp với hộp chỉ cho biết MedSAM2 không lệch khỏi prompt; nó **không** xác minh rằng hộp đó là nốt thật. Vì vậy quy tắc mask–hộp là kiểm nhất quán. Nguồn đối chiếu độc lập với bộ phát hiện theo thiết kế ban đầu gồm:

- ~~**CT-CLIP:** xác suất “có nốt” ở mức cả ca~~ (bỏ ngày 28/12/2026, xem trên).
- **Luật HU và hình thái** (đặc tả dưới đây): tính trực tiếp từ CT gốc trong vùng hộp phát hiện.

**Luật HU và hình thái (ghi ngày 28/12/2026, trước khi tính bất kỳ đặc trưng nào).** Thay danh sách ban đầu (HU trung bình ngoài \[-800; 400\], thể tích so với hình cầu, dính thành ngực). Đầu vào chỉ là CT và hộp của RetinaNet; **không dùng mask MedSAM2 và không dùng điểm của bộ phát hiện**. Vị trí hộp vẫn do RetinaNet đưa ra, nên độc lập ở đây là độc lập về cách đánh giá, không phải về vị trí.

- Ngưỡng mật độ cố định **-500 HU** (đã chọn trên validation TN1 cho baseline, không chọn lại).
- Vùng tìm: hộp nới thêm nửa kích thước mỗi phía. Lấy thành phần liên thông 26 của voxel > -500 HU có nhiều voxel nằm trong hộp nhất.
- Ba đặc trưng: (1) `hu_box_fill` = số voxel của thành phần trong hộp / số voxel hộp (thấp: không có khối đặc); (2) `hu_elongation` = căn của tỉ số hai trị riêng lớn nhất của tọa độ (mm) các voxel thành phần (cao: dạng ống, thường là mạch máu; phương sai trong một voxel, spacing²/12, được cộng vào đường chéo hiệp phương sai để trị riêng không bằng 0; ghi thêm khi cài đặt, trước khi xem đặc trưng, nên với lát dày một khối rất nhỏ cũng có thể vượt ngưỡng độ dài); (3) `hu_outside_fraction` = phần của thành phần nằm ngoài hộp (cao: còn chạy tiếp, mạch máu hoặc thành ngực). Không có thành phần nào thì `hu_box_fill` = 0.
- Vi phạm **bất kỳ** điều kiện nào (`hu_box_fill` < min_fill, `hu_elongation` > max_elongation, `hu_outside_fraction` > max_outside) thì gắn đúng **một** cờ `hu_shape_review`.
- **Mức “cao”** = luật HU đã chạy được **và** nốt không có cờ nào (kể cả `mask_box_disagree`, `lobe_uncertain`). “Trung bình” = một cờ, hoặc luật HU không chạy được. “Thấp” = từ hai cờ.

**Chọn ngưỡng (chỉ trên LIDC validation, quy tắc định trước).** Lưới: min_fill {0,05; 0,1; 0,15; 0,2; 0,25; 0,3}, max_elongation {1,5; 2; 2,5; 3; 3,5; 4}, max_outside {0,2; 0,3; 0,4; 0,5; 0,6; 0,7}. Chọn bộ có chỉ số Youden lớn nhất (tỉ lệ bị cờ ở phát hiện sai trừ tỉ lệ bị cờ ở phát hiện đúng); hòa thì lấy bộ gắn cờ ít nhất, sau đó lỏng nhất. Nếu có dưới 10 phát hiện đúng hoặc sai, hoặc Youden tốt nhất ≤ 0, giữ mặc định (0,2; 2,5; 0,5). Khóa và commit trước khi chạy test.

**Đánh giá test, đúng một lần:** precision theo mức trên cùng tập phát hiện với bảng TN1, kèm chênh lệch precision cao trừ trung bình (KTC 95% bootstrap theo bệnh nhân). Chỉ nói mức “cao” tốt hơn nếu khoảng tin cậy nằm trên 0; không chỉnh lại sau khi xem.

**Kết quả (28/12/2026, `eval/results/tn1_levels.md`).** Ngưỡng khóa trên val: min_fill 0,15, max_elongation 2,0, max_outside 0,7 (bắt 18/22 phát hiện sai, gắn cờ oan 24/51 phát hiện đúng). Test: cao 0,73 (35/48), trung bình 0,79 (52/66), thấp 0,30 (7/23); cao trừ trung bình −0,059 \[−0,198; +0,060\]. **Mức “cao” không tốt hơn “trung bình”**; không chỉnh lại.

**Hạn chế:** luật được thêm **sau khi đã xem kết quả TN1 test**; validation chỉ có khoảng 73 hộp nên ngưỡng kém chắc chắn; nốt kính mờ dưới -500 HU có thể bị gắn cờ oan.

**Bảng 4.2. Quy tắc của Verifier**

| **Tình huống** | **Loại** | **Cách đo** | **Kết luận** |
|---|---|---|---|
| Hộp phát hiện không có mask | Toàn vẹn | So id hộp với id nốt | Cờ cấp ca “box_without_mask” |
| Nốt: mask MedSAM2 so với hộp RetinaNet | Nhất quán | IoU 3D giữa bbox của mask và hộp; tỉ lệ mask ngoài hộp | IoU \< \[0,50\] hoặc ngoài hộp \> \[30\]% → cờ “mask_box_disagree” |
| Nốt: luật HU và hình thái | Độc lập | Độ lấp đầy hộp, độ dài, phần ra ngoài hộp của khối > -500 HU | Cờ “hu_shape_review” |
| Thùy phổi | Toàn vẹn | lungmask: thùy phủ \> 50% mask | Không đạt → “unknown”, cờ “lobe_uncertain” |
| Xơ: VFM so với baseline | Độc lập | Chênh lệch phần trăm xơ; Dice giữa hai mask | Chênh \> \[5\] điểm % → cờ |
| Xơ: CT-CLIP so với phần trăm xơ | Độc lập | CT-CLIP âm tính nhưng % xơ cao, hoặc ngược lại | Cờ “mâu thuẫn sàng lọc” |

Các ngưỡng trong ngoặc vuông được chọn trên tập validation của TN1 và báo cáo trong Chương 6. Giả mã tính độ chắc chắn cho một nốt:

> def nodule_confidence(nodule, thresholds):
>
> flags = \[\]
>
> if nodule.mask_box_iou \< thresholds.min_box_iou or nodule.mask_outside_box_fraction \> thresholds.outside_box_fraction:
>
> flags.append('mask_box_disagree')
>
> flags += hu_shape_flags(nodule, thresholds)
>
> if nodule.lobe == 'unknown':
>
> flags.append('lobe_uncertain')
>
> level = 'high' if not flags and hu_checked else ('medium' if len(flags) \< 2 else 'low')
>
> return level, flags

**Đánh giá (RQ4):** trên LIDC-IDRI (TN1, tập test), báo cáo **precision theo từng mức tin cậy** (cao, trung bình, thấp): tỉ lệ phát hiện ở mức đó là đúng. Một phát hiện đúng khi ghép được với nốt chuẩn và Dice ≥ \[0,5\]. Verifier có ích khi precision giảm dần từ mức cao xuống thấp; kèm số phát hiện ở mỗi mức và khoảng tin cậy. Bảng TN1 ban đầu (`tn1.md`) chỉ có hai mức vì chưa có nguồn độc lập; bảng có mức “cao” là phân tích bổ sung theo luật HU ở trên.

### 4.2.4. Guideline, Writer và Critic

**Guideline** tạo truy vấn từ phát hiện (ví dụ “nốt đặc 8 mm CT sàng lọc nền”), gọi RAG và trả khuyến nghị kèm trích dẫn \[tài liệu, mục, trang\]. **Writer** soạn báo cáo theo khuôn cố định gồm Kỹ thuật, Kết quả nốt phổi, Kết quả xơ phổi, Nhận định, Khuyến nghị, Cờ không chắc chắn và Giới hạn; mọi con số được điền qua placeholder từ JSON. **Critic** gồm hai lớp. Lớp 1 bằng code, không phụ thuộc LLM: mọi con số so với JSON (sai lệch cho phép ±0,1); mỗi dòng chỉ chứa số của đúng một nốt và có nhãn của nốt đó; đơn vị khớp loại trường (mm, mm³, HU, %); đủ bảy mục, dòng bắt buộc và cờ; không có câu khẳng định chẩn đoán (mẫu ở `configs/critic_rules.yaml`, so trên văn bản đã bỏ dấu; bỏ qua cụm phủ định/mục đích và câu có trích dẫn \[tài liệu, mục, trang\]). Lớp 2 bằng LLM chấm theo tiêu chí (khuyến nghị có trích dẫn, ngôn từ thận trọng). Khi duyệt: thiếu mục hoặc dòng bắt buộc thì từ chối; câu chẩn đoán do AI soạn còn nguyên văn (không tính khác biệt hoa thường, khoảng trắng, markdown, dấu câu cuối) thì từ chối; câu chẩn đoán bác sĩ tự viết chỉ được ghi cảnh báo. Bộ lọc theo mẫu không bắt được mọi cách diễn đạt. **Hạn chế:** bác sĩ chỉ cần sửa một từ trong câu chẩn đoán do AI soạn là câu được coi là của bác sĩ và duyệt được; khi đó chỉ có cảnh báo trong report.json. Writer được sửa tối đa hai vòng. Báo cáo không dùng dấu phân cách hàng nghìn; gặp dạng như 1.436,8 thì Critic và bước duyệt cảnh báo yêu cầu viết lại.

## 4.3. Luồng xử lý và đồ thị trạng thái

<img src="media/5638e6580d87756d6bf43da2cdd5ce9d391d650b.png" style="width:5.625in;height:1.78125in" />

```mermaid
flowchart LR
  A[Nhận ca, ẩn danh] --> B[Tiền xử lý] --> C[CT-CLIP sàng lọc]
  C --> D["RetinaNet hộp → MedSAM2 mask → đo nốt"] --> E["Xơ: phân đoạn → % xơ"] --> F[Verifier] --> G[Guideline + Writer] --> H[Critic] --> I[Bác sĩ duyệt]
  H -- chưa đạt --> G
```

*Hình 4.2. Luồng xử lý một ca CT*

<img src="media/7004924f27ace020ec8bf5552d5d8f452696410d.png" style="width:5.625in;height:1.51042in" />

*Hình 4.3. Đồ thị trạng thái LangGraph của hệ đa tác tử*

**Trạng thái dùng chung:**

> class CaseState(TypedDict):
>
> study_id: str
>
> task: Literal\['full_read', 'qa', 'experiment'\]
>
> run_config: dict \# models: vfm\|baseline\|both; agents: single\|multi
>
> preprocess: dict \| None
>
> screening: dict \| None \# CT-CLIP probabilities
>
> model_outputs: dict \# {'medsam2': ..., 'retinanet': ..., 'vista3d': ...}
>
> findings: list\[dict\] \# merged by Verifier
>
> uncertainty_flags: list\[dict\]
>
> guideline_hits: list\[dict\]
>
> draft_report: dict \| None
>
> critic_issues: list\[str\]
>
> revision_count: int
>
> status: Literal\['processing', 'awaiting_review', 'approved', 'failed'\]

## 4.4. Thiết kế các công cụ

**Bảng 4.3. Các công cụ MCP**

| **Công cụ**             | **Mô hình**               | **Đầu vào / prompt**               | **Đầu ra**               | **Ghi chú GPU 8 GB** |
|-------------------------|---------------------------|------------------------------------|--------------------------|----------------------|
| preprocess_ct           | SimpleITK + lungmask      | Ảnh CT                             | NIfTI, mask phổi/thùy    | Nhẹ                  |
| screen_ct_clip          | CT-CLIP                   | Ảnh + bộ câu prompt                | Xác suất từng bất thường | Kiểm tra khi cài     |
| detect_nodules          | RetinaNet 3D (MONAI)      | Ảnh                                | Hộp + điểm tin cậy       | Theo config bundle   |
| segment_nodule_medsam2  | MedSAM2                   | Ảnh + hộp 2D lát giữa              | Mask 3D nốt              | Nhẹ                  |
| segment_lobes       | lungmask (VISTA3D: hướng phát triển) | Ảnh             | Mask 5 thùy              | Nhẹ                  |
| segment_fibrosis_vfm    | MedSAM2 / đầu dò few-shot | Ảnh + vùng nghi ngờ hoặc đặc trưng | Mask xơ, % xơ            | Tùy phương án        |
| segment_fibrosis_nnunet | nnU-Net                   | Ảnh                                | Mask xơ, % xơ            | Huấn luyện qua đêm   |
| compare_findings        | Code                      | Đầu ra nhiều mô hình               | Đồng thuận, cờ           | CPU                  |
| search_guidelines       | Hybrid RAG                | Truy vấn                           | Đoạn + trích dẫn         | CPU                  |

### 4.4.1. Tiền xử lý

1.  Đọc DICOM bằng SimpleITK hoặc pydicom; xóa các thẻ định danh theo danh sách cơ bản của chuẩn DICOM PS3.15; ghi cờ anonymized chỉ khi bước này thực sự chạy.

2.  Lưu ảnh HU ở spacing gốc, hướng LPS (không cắt cửa sổ, không resample) để mỗi mô hình tự resample và áp cửa sổ riêng; giá trị dưới -1024 HU (vùng ngoài FOV: -2000, -2048, -3024) được kẹp về -1024 và số voxel đã kẹp ghi vào `clamped_voxels` trong meta.json.

3.  Tách phổi và năm thùy bằng lungmask; nếu không tách được thùy, ghi thùy là “không xác định” thay vì đoán. Thùy lấy từ LTRCLobes **thô** (không hậu xử lý của lungmask, không fusion với R231), rồi: (1) chỉ giữ nhãn nằm trong mặt nạ phổi R231, (2) giữ khối liên thông lớn nhất của mỗi thùy, (3) voxel phổi chưa có nhãn được gán nhãn của voxel có nhãn gần nhất (`lobe_fill="nearest"`). meta.json ghi `lobes_outside_lung_fraction` (tỉ lệ nhãn thùy thô nằm ngoài R231, tính trước khi cắt) và `lobe_filled_percent`, để còn phát hiện nếu R231 bỏ sót phổi. Fusion bị bỏ vì mất hơn 8 phút trên CT xơ (hậu xử lý CPU bậc hai theo số thành phần liên thông). So sánh trên 8 ca ở `eval/results/lobes_clip.csv`; đó là độ đồng thuận giữa các phương pháp, không phải độ chính xác so với nhãn chuẩn.

    **Phát hiện (ca OSIC `case-5cf1ea395940`):** LTRCLobes gán nhãn RLL cho cả đệm bàn chụp (khối ngoài phổi, chạy suốt 433 lát, HU trung vị khoảng −900). Hậu xử lý của lungmask chỉ giữ một khối cho mỗi nhãn trên toàn ảnh và đã giữ khối ở đệm, bỏ RLL thật (473 mL trong phổi); sau đó vùng RLL thật bị gán cho RML và RUL. Mặt nạ R231 của ca này đúng. Vì vậy phải cắt theo mặt nạ phổi **trước** khi chọn khối lớn nhất. **Hạn chế:** nếu R231 bỏ sót một vùng phổi thì vùng đó không có nhãn thùy. (Các số 473 mL, HU khoảng −900 ở đoạn này và thời gian fusion hơn 8 phút ở đoạn trên là số đo thủ công một lần, không lưu thành file kết quả; đo lại trước khi đưa vào báo cáo.)

    Bước thùy chạy trong tiến trình con và bị ngắt sau 300 giây; khi đó giữ mặt nạ phổi R231, `lobes_status="timeout"`, thùy không xác định, ghi vào meta.json và log, và lô vẫn chạy tiếp.

4.  Lưu ảnh và mask dạng NIfTI cùng tệp JSON metadata (spacing, thể tích phổi). **Không báo kết quả hỏng là thành công:** mặt nạ phổi dưới 500 mL (lựa chọn thiết kế; mặt nạ thật nhỏ nhất trên 28 ca OSIC là 1871 mL) cho `lung_status="error"` kèm lý do, không lưu mặt nạ; chỉ cần một thùy rỗng thì `lobes_status="unknown"`. **Log không chứa thông tin bệnh nhân:** chỉ in `case_id` (hoặc khóa băm của đầu vào khi chưa có `case_id`); chỉ in nội dung của lỗi do mã nguồn tự viết, lỗi của thư viện chỉ in loại lỗi và vị trí trong mã, vì thông báo của chúng có thể chứa đường dẫn, UID hoặc tên.

5.  **Kiểm tra thang HU (`hu_suspect`).** Một số CT (đã gặp ở OSIC) lưu giá trị pixel lệch khoảng −1000 HU nhưng thẻ RescaleIntercept vẫn bằng 0, nên mô mềm hiện ra khoảng −1000 HU; phép kẹp −1024 sau đó che mất lỗi. Mỗi ca được gắn cờ `hu_suspect=true` nếu (a) HU trung vị trong mặt nạ phổi (chỉ xét khi mặt nạ có ít nhất 1000 voxel) nằm ngoài [−950, −600], hoặc (b) hơn 20% số voxel “trong cơ thể” bị kẹp. Cả ba giá trị `hu_suspect`, `lung_median_hu` và `clamped_fov_fraction` được ghi vào meta.json. **Định nghĩa “trong cơ thể”:** các voxel nằm trong elip nội tiếp của từng lát axial, vì vùng ngoài FOV bình thường nằm ở bốn góc ảnh (khoảng 21% voxel). **Hạn chế:** máy có vùng FOV tròn nhỏ hơn elip nội tiếp làm tỉ lệ bị kẹp cao hơn thực tế, nên có thể bị gắn cờ nhầm; ngưỡng 20% và khoảng [−950, −600] là lựa chọn thiết kế, chưa hiệu chỉnh trên dữ liệu. Cờ chỉ phát hiện, không tự sửa HU.

    **Cờ `lobe_lung_mismatch` (nghi ngờ mặt nạ thùy).** Bật khi hơn 5% số voxel có nhãn thùy nằm ngoài mặt nạ phổi R231 (`lobes_outside_lung_fraction` > 0,05). Tỉ lệ tính trên nhãn thô. Cờ báo rằng nhãn thùy thô có nhiều phần ngoài phổi (LTRCLobes nhầm, hoặc R231 sót phổi): mặt nạ thùy cần xem lại, dù đã được làm sạch. Ca bị cờ **không bị loại khỏi TN3** (TN3 chỉ dùng mặt nạ phổi), chỉ bị loại khỏi các phân tích cần thùy. Ngưỡng 5% là lựa chọn thiết kế. **Hạn chế:** cờ không bắt được nhãn thùy sai nhưng vẫn nằm trong phổi, không chạy được khi bước thùy timeout hoặc lỗi (`summary` đếm ở nhóm `lobe_mismatch_not_checked`), và chưa kiểm chứng R231 có bỏ sót vùng xơ đặc hay không.

    **Quy tắc loại ca:** mọi ca có `hu_suspect=true` bị loại khỏi tất cả thí nghiệm (TN1–TN5) và khỏi tiêu chí chọn ca. Báo cáo ghi số ca bị loại theo từng bộ dữ liệu cùng lý do (HU trung vị trong phổi hoặc tỉ lệ voxel bị kẹp).

    **Kết quả tiền xử lý 30 ca OSIC ứng viên** (17/12/2026, mã ở commit `88dc592`, lungmask 0.2.22): xử lý được 29 ca; 1 ca lỗi (vị trí lát trùng nhau, hai ảnh cho mỗi vị trí); 2 ca `hu_suspect` bị loại khỏi mọi thí nghiệm; còn **27 ca sạch dùng được cho TN3** (cần 20). Trong 27 ca đó, 5 ca bị cờ `lobe_lung_mismatch`, còn 22 ca cho các phân tích cần thùy. Không ca nào timeout ở bước thùy.

### 4.4.2. Luồng nốt phổi

RetinaNet đề xuất các hộp 3D kèm điểm tin cậy. Với mỗi hộp, code lấy lát giữa và hộp 2D tương ứng làm prompt cho MedSAM2; MedSAM2 lan truyền ra mask 3D. Từ mask tính đường kính trục dài, đường kính trung bình hai trục, thể tích, HU trung bình và thùy (giao với mask thùy). Khi đưa vào báo cáo, kích thước nốt theo quy ước đo của Lung-RADS v2026 (Note 2: trục dài và trục ngắn làm tròn đến mm nguyên, đường kính trung bình tính từ đó rồi làm tròn đến mm nguyên; Note 3: tăng trưởng là tăng ≥ 2 mm đường kính trung bình trong 12 tháng); các ngưỡng phân loại chỉ lấy từ PDF, không tự đặt. Cách áp dụng quy ước này vào số đo nội bộ và vào dung sai của Critic được chốt ở W2-1. Phương án so sánh là đường kính ước lượng trực tiếp từ hộp RetinaNet, đối chiếu với đường viền của bác sĩ trong LIDC-IDRI.

**Bộ phát hiện (cài đặt ở W1-4).** MONAI bundle `lung_nodule_ct_detection` 0.6.11; mạng được dựng từ class của MONAI theo `inference.json`, chỉ tải trọng số (kiểm SHA-256). Bundle làm việc trong hệ RAS, đầu ra công cụ đổi về LPS (mm) và chỉ số voxel của ảnh đầu vào. Trọng số được huấn luyện với tâm anchor tại `chỉ_số × stride`, còn MONAI 1.6 đặt tại `chỉ_số × stride + stride//2`; không bù thì mọi hộp lệch khoảng 1/4 cạnh (đo trên 2 ca LUNA16: tới 12.5 mm ở nốt 25 mm; sau khi bù còn 0.3–3.8 mm). Dự án dùng anchor generator tự bù. Patch trong config (512×512×192) không vừa GPU 8 GB: công cụ giảm dần và ghi patch thực dùng (đã gặp 384×384×160, VRAM tối đa khoảng 4.7 GB). Công cụ chỉ trả hộp có điểm ≥ 0.5 (chưa tinh chỉnh; sẽ chọn trên LIDC validation).

**Cài đặt MedSAM2 (W2-1, chưa chạy với trọng số thật).** Gói `sam2` của MedSAM2 không có trên PyPI và cài từ git sẽ kéo thêm một bản torch, nên `scripts/download_medsam2.py` clone commit `332f30d4` vào `$DATA_DIR/models/medsam2/src` (kiểm lại commit khi nạp) và tải `MedSAM2_latest.pt` (mặc định của script CT 3D của tác giả; kiểm SHA-256). Đầu vào: cửa sổ phổi [-1350, 150] HU (chuẩn lâm sàng, chưa so trên validation), lát 512×512; chỉ đưa vào các lát quanh hộp (lề bằng bề dày hộp, ít nhất 5 lát); prompt là lát giữa và hộp 2D, lan truyền hai chiều; giữ thành phần liên thông lớn nhất chạm hộp. Tắt lấp lỗ vì cần extension CUDA biên dịch. `nodule_type` có trong schema, mặc định `not_assessed`, chưa mô hình nào điền.

**Đánh giá TN1 (`eval/tn1_nodule.py`).** Đường viền lấy từ `data/lidc_dump_annotations.py` (môi trường pylidc tách riêng), dựng mask theo tọa độ vật lý của từng lát DICOM; điểm ảnh nằm trên đường viền không tính là nốt. Ngưỡng HU của baseline chọn trên validation trong {-700…-200} theo Dice trung bình. Ghép hộp–nốt khi tâm hộp cách tâm nốt nhỏ hơn bán kính trục dài. Khoảng tin cậy 95% bootstrap theo bệnh nhân. Ca bị tiền xử lý từ chối (ví dụ vị trí lát trùng; có trong `errors.jsonl`) và ca `hu_suspect` bị loại và ghi số, lý do vào bảng, nên số ca thực tế có thể ít hơn 95 (30/65). Bảng precision theo mức tin cậy bỏ ca thiếu hoặc nghi ngờ mask thùy; bảng gốc `tn1.md` có trước luật HU nên không có mức "cao". File ngưỡng HU ghi cấu hình đã dùng để chọn, tập test từ chối nếu cấu hình khác.

### 4.4.3. Luồng xơ phổi

| **Phương án**          | **Cách làm**                                                                                                 | **Số nhãn cần** |
|------------------------|--------------------------------------------------------------------------------------------------------------|-----------------|
| A. Zero-shot có gợi ý  | Lấy vùng nghi ngờ trong phổi theo ngưỡng HU ở đáy và dưới màng phổi → hộp prompt cho MedSAM2 → hợp nhất mask | 0               |
| B. Few-shot đầu dò nhẹ | Đặc trưng từ bộ trích đặc trưng 3D (đóng băng) + decoder nhỏ huấn luyện trên k ca                            | k = 5, 10       |
| Baseline               | nnU-Net huấn luyện trên cùng k ca                                                                            | k = 5, 10       |

**Bộ trích đặc trưng đã chọn (28/12/2026): CT-FM** (`project-lighter/ct_fm_feature_extractor`, Apache 2.0; 820 MB VRAM cho patch 112³, lưới đặc trưng 28³). VoxelFM (600 MB, lưới 8³) không dùng trong TN3 vì lưới quá thô cho phân đoạn.

### 4.4.4. Định dạng đầu ra của công cụ

> {
>
> "study_id": "CT-000123",
>
> "model": {"name": "medsam2", "version": "\<ghi đúng phiên bản\>"},
>
> "status": "ok", // ok \| stub \| model_unavailable \| error
>
> "nodules": \[
>
> {"id": 1, "box_source": "retinanet3d", "diameter_mm": 8.2,
>
> "volume_mm3": 289.0, "mean_hu": -35.0, "lobe": "RUL", "detector_score": 0.91,
>
> "nodule_type": "solid", "mask_box_iou": 0.78}
>
> \],
>
> "warnings": \[\]
>
> }
>
> Số liệu trong ví dụ chỉ minh họa định dạng. Khi mô hình chưa sẵn sàng, công cụ trả status = model_unavailable và danh sách rỗng.
>
> nodule_type: solid / part_solid / ground_glass / not_assessed. Khi không có bộ phân loại, ghi not_assessed (không đoán). Nhãn chuẩn lấy từ điểm texture 1–5 của LIDC-IDRI (trung vị các bác sĩ): 1–2 → ground_glass, 3 → part_solid, 4–5 → solid; ánh xạ này là quy ước của đề tài.
>
> status = stub chỉ dùng cho bản demo khung: công cụ suy kết quả từ đáp án đã biết của ca CT tổng hợp, không có điểm tin cậy hay xác suất; giao diện và báo cáo phải ghi “DỮ LIỆU MÔ PHỎNG”.

## 4.5. Thiết kế hệ RAG

- **Nguồn:** PDF chính thức Lung-RADS v2026 (ACR, phát hành 11/2026, bản “Table and Notes”), hướng dẫn Fleischner 2017, hướng dẫn IPF 2022 (ATS/ERS/JRS/ALAT). PDF có bản quyền ACR, đặt ngoài repo ở `~/datasets/guidelines/`, không đưa vào git.

- **Chia đoạn:** theo mục và bảng, 300–600 token, chồng lấp 10–15%; metadata gồm tên tài liệu, phiên bản, tiêu đề mục, số trang thật.

- **Truy xuất:** BM25 kết hợp vector bge-m3, gộp RRF (k = 60), sắp xếp lại bằng bge-reranker-v2-m3, giữ 3–5 đoạn.

- **Trả lời:** bắt buộc trích dẫn; không có đoạn phù hợp thì trả lời không tìm thấy. *Giới hạn đã biết (W1-5):* chưa có ngưỡng "không tìm thấy"; công cụ luôn trả top-k. Điểm top-1 (RRF, rerank) của mọi câu, kể cả câu ngoài phạm vi, được lưu trong `eval/results/rag_eval.csv` để chọn ngưỡng từ dữ liệu sau.

- **Cài đặt (W1-5):** `rag/ingest.py` đọc PDF bằng pypdf theo *hồ sơ riêng từng tài liệu* (phông và cỡ chữ quyết định đâu là tiêu đề; Lung-RADS tách theo Category và Note; dừng ở mục "References"). `rag/retriever.py` có 4 chế độ (`vector`, `bm25`, `rrf`, `rrf_rerank`); mô hình nạp từ `$DATA_DIR/models/rag/` (`local_files_only`), thiếu mô hình thì `status="error"`, thiếu chỉ mục thì `model_unavailable`, không tự đổi phương pháp. Mô hình ghim theo commit Hugging Face; chỉ mục lưu băm SHA-256 của chunk và PDF nguồn.

- **Số trang:** trích dẫn dùng *số trang PDF đếm từ 1*. Số trang in trên giấy (Fleischner 228–243, IPF e21…) lưu ở `printed_page`, không dùng để chấm. Trích dẫn do code dựng (`[Tài liệu, mục …, trang N]`); Writer chỉ viết `{guideline_N.citation}`. Critic miễn kiểm chẩn đoán cho câu chỉ khi mọi trích dẫn trong câu đúng là trích dẫn do công cụ trả về cho ca đó; trích dẫn lạ bị báo lỗi, số trang trong trích dẫn thật không bị coi là số đo.

- **Hạn chế (W1-5):** (1) câu có trích dẫn thật vẫn được miễn kiểm chẩn đoán, nên "… ung thư phổi [trích dẫn thật]" qua được Critic; bác sĩ duyệt là chốt cuối. (2) Truy vấn của nút guideline còn cố định ("lung nodule follow-up recommendation"), chưa theo đặc điểm ca (xơ phổi, kích thước), và chưa có ngưỡng "không tìm thấy". (3) Mẫu `forbidden_claims` là regex, không bắt được mọi cách diễn đạt (ví dụ "Nốt 3 ác tính" không có "là"). (4) Retriever giữ khóa thư mục Qdrant suốt tiến trình: không xây lại chỉ mục khi app đang chạy.
- **Hạn chế dữ liệu:** một số khuyến cáo in nghiêng đậm trong PDF IPF mất khoảng trắng ngay trong PDF, nên BM25 kém hơn ở các đoạn đó. Tên mục là tên đọc từ phông chữ, có thể khác cách người đọc gọi; vì vậy báo thêm recall@3 chỉ xét tài liệu và trang.

- **Đánh giá (W1-5):** bộ ~30 câu hỏi guideline trong eval/rag_queries.jsonl, phủ cả ba tài liệu; mỗi câu có đáp án \[tài liệu, mục, trang\] do người dùng tra trong PDF. **Tỉ lệ trích dẫn đúng** = tỉ lệ câu mà trích dẫn đứng đầu đúng tài liệu, mục và trang; báo thêm tỉ lệ đúng trong top 3, recall@3 và MRR cho 4 cấu hình truy xuất. Chỉ số này đo truy xuất và metadata trích dẫn, không đo nội dung câu trả lời do LLM viết.

## 4.6. Thiết kế cơ sở dữ liệu

**Bảng 4.4. Thiết kế cơ sở dữ liệu**

| **Bảng**     | **Trường chính**                                                                               | **Ghi chú**          |
|--------------|------------------------------------------------------------------------------------------------|----------------------|
| studies      | study_id, nguồn dữ liệu, spacing, trạng thái, created_at                                       | Chỉ lưu mã giả       |
| model_runs   | run_id, study_id, tool, model_name, model_version, config_hash, thời gian, VRAM tối đa, status | Truy vết mô hình     |
| findings     | finding_id, study_id, loại, giá trị đo, run_id nguồn                                           | Nốt, xơ, thùy        |
| agreements   | study_id, cặp mô hình, chỉ số đồng thuận, cờ                                                   | Đầu ra Verifier      |
| reports      | report_id, study_id, bản nháp, bản duyệt, trạng thái, người duyệt                              | Lưu cả nháp và duyệt |
| agent_traces | trace_id, agent, tool, token, thời gian, lỗi                                                   | Nhật ký              |

## 4.7. Thiết kế API

**Bảng 4.5. Thiết kế API**

| **Phương thức** | **Đường dẫn**                | **Chức năng**                 |
|-----------------|------------------------------|-------------------------------|
| POST            | /studies                     | Tải ca CT, trả study_id       |
| POST            | /studies/{id}/run            | Chạy phân tích với run_config |
| GET             | /studies/{id}                | Trạng thái và tóm tắt         |
| GET             | /studies/{id}/findings       | Phát hiện hợp nhất và cờ      |
| GET             | /studies/{id}/report         | Báo cáo nháp hoặc đã duyệt    |
| POST            | /studies/{id}/report/approve | Bác sĩ duyệt; tiếp tục đồ thị |
| POST            | /studies/{id}/chat           | Hỏi đáp về ca                 |
| POST            | /experiments                 | Chạy thí nghiệm hàng loạt     |

## 4.8. Thiết kế giao diện

- **Trang tải ca:** tải tệp, chọn cấu hình chạy, xem tiến trình.

- **Trang xem ca:** thanh trượt lát cắt; lớp phủ mask nốt (màu nhấn), hộp RetinaNet (viền), mask xơ (bán trong suốt); bảng phát hiện có cột độ chắc chắn và cờ.

- **Trang báo cáo:** báo cáo nháp, các cờ nổi bật ở đầu, nút sửa và duyệt; dòng “Báo cáo do AI soạn nháp – cần bác sĩ duyệt”.

- **Trang thí nghiệm:** chọn bộ ca và cấu hình, xem bảng kết quả.

- **Chế độ demo:** cùng giao diện nhưng đọc kết quả tính sẵn.

## 4.9. Bảo mật và đạo đức

- Ẩn danh DICOM khi nhận; chỉ lưu mã giả.

- Chỉ gửi JSON số liệu (không gửi ảnh) tới LLM qua API; không đưa khóa API vào mã nguồn hay ảnh Docker.

- Giao diện demo trên cloud có đăng nhập; tắt máy cloud khi không dùng.

- Tuân thủ giấy phép từng VFM; mô hình chỉ cho nghiên cứu thì không dùng ngoài phạm vi nghiên cứu.

- VISTA3D: mã nguồn Apache 2.0; trọng số theo giấy phép phi thương mại của NVIDIA, chỉ cho nghiên cứu.

- CT-RATE: CC BY-NC-SA 4.0; không phân phối lại dữ liệu; bắt buộc trích dẫn trong báo cáo và README.

## 4.10. Công nghệ và hạ tầng

| **Nhóm**          | **Công nghệ**                                                                                                  |
|-------------------|----------------------------------------------------------------------------------------------------------------|
| Học sâu, ảnh y tế | Python 3.11, PyTorch (CUDA 12.8), MONAI, nnU-Net v2, SimpleITK, pydicom, lungmask                              |
| VFM               | MedSAM2, CT-CLIP, CT-FM                                       |
| Tác tử            | LangGraph, MCP Python SDK, Gemini API (Google AI Studio)                                                       |
| RAG               | Qdrant, bge-m3, bge-reranker-v2-m3, rank-bm25                                                                  |
| Hệ thống          | FastAPI, Gradio, SQLite                                                                                        |
| Phát triển        | WSL2 Ubuntu, uv, VS Code, Claude Code, Git/GitHub, 3D Slicer, Weights & Biases                                 |
| Hạ tầng           | PC RTX 5060 8 GB (phát triển); RunPod RTX A5000/A40 (thí nghiệm nặng, demo); laptop RTX 3050 6 GB (trình diễn) |

## 4.11. Triển khai và vận hành

Hệ thống được phát triển trên máy cá nhân và triển khai linh hoạt trên ba môi trường, tùy mục đích sử dụng:

| **Môi trường**     | **Cấu hình**                                                             | **Vai trò**                                                                       |
|--------------------|--------------------------------------------------------------------------|-----------------------------------------------------------------------------------|
| Máy phát triển     | WSL2 Ubuntu, RTX 5060 8 GB, RAM 32 GB                                    | Viết mã, gỡ lỗi, chạy MedSAM2 và RetinaNet, huấn luyện nnU-Net và đầu dò few-shot |
| GPU cloud (RunPod) | Mẫu PyTorch 2.8 CUDA 12.8; RTX A5000 24 GB hoặc A40 48 GB; ổ lưu trữ bền | Chạy CT-CLIP trên nhiều ca; máy chạy demo khi thuyết trình               |
| Laptop trình diễn  | RTX 3050 6 GB, RAM 16 GB                                                 | Mở giao diện từ cloud; chế độ demo và video dự phòng                              |

Hệ thống được đóng gói bằng Docker: ảnh chứa mã nguồn và thư viện, không chứa dữ liệu, trọng số hay khóa API. Dữ liệu và trọng số được gắn từ ổ lưu trữ bền. Giao diện Gradio trên cloud bật đăng nhập bằng tài khoản và mật khẩu đọc từ biến môi trường. Máy cloud chỉ được bật khi chạy thí nghiệm hoặc trình diễn và được tắt ngay sau đó.

**Chế độ demo** phục vụ trình diễn khi không có GPU mạnh hoặc mất kết nối: một script chạy trước các ca mẫu trên máy có GPU, lưu mask, JSON, ảnh lớp phủ và báo cáo vào thư mục demo_cases; giao diện ở chế độ DEMO_MODE đọc trực tiếp các kết quả này. Phần tác tử và hỏi đáp vẫn chạy thật vì chỉ cần gọi API LLM.

## 4.12. Kiểm thử

- **Kiểm thử đơn vị:** đọc ảnh, chuyển tọa độ thế giới sang voxel, tính Dice, đường kính, phần trăm xơ, quy tắc Verifier, kiểm tra số liệu của Critic; dùng ảnh giả tạo bằng numpy để không cần dữ liệu thật.

- **Kiểm thử tích hợp:** chạy toàn bộ đồ thị tác tử với LLM giả lập và công cụ giả lập trả JSON cố định, kiểm tra các nhánh: không có nốt, mô hình không sẵn sàng, Critic phát hiện số sai, quá số vòng sửa.

- **Kiểm thử hồi quy kết quả:** lưu kết quả của 3 ca mẫu; mỗi khi đổi mô hình hoặc prompt, so sánh để phát hiện thay đổi ngoài ý muốn.

- **Kiểm thử thủ công:** xem ảnh lớp phủ trên 3D Slicer hoặc giao diện để xác nhận vị trí nốt và vùng xơ.

# CHƯƠNG 5. DỮ LIỆU VÀ PHƯƠNG PHÁP THỰC NGHIỆM

## 5.1. Dữ liệu

**Bảng 5.1. Dữ liệu sử dụng**

| **Bộ dữ liệu**       | **Nội dung**                             | **Số ca dùng**           | **Dùng cho**                 |
|----------------------|------------------------------------------|--------------------------|------------------------------|
| LUNA16               | 888 ca CT, vị trí và đường kính nốt      | subset0 (~89 ca)         | Kiểm tra pipeline, RetinaNet |
| LIDC-IDRI            | 1.018 ca CT, đường viền nốt của 4 bác sĩ | 95 ca ngoài LUNA16       | TN1 phân đoạn và đo nốt      |
| CT-RATE (validation) | CT ngực kèm 18 nhãn bất thường           | \[~200\] ca              | TN2 sàng lọc zero-shot       |
| OSIC                 | CT bệnh nhân xơ phổi kèm FVC             | 20 ca tự gán nhãn        | TN3 phân đoạn xơ             |
| Bộ đầu–cuối          | Lấy từ LIDC (ngoài LUNA16) và CT-RATE    | \[20–30\] ca             | TN5 cấy lỗi                  |
| Hướng dẫn            | PDF Lung-RADS v2026, Fleischner, IPF     | 3 tài liệu, ~30 câu hỏi  | RAG, tỉ lệ trích dẫn đúng    |

> Tránh rò rỉ dữ liệu: RetinaNet (MONAI) đã huấn luyện trên LUNA16 nên không đánh giá trên LUNA16; CT-CLIP huấn luyện trên tập train của CT-RATE nên chỉ dùng tập validation; các ca dùng huấn luyện đầu dò few-shot và nnU-Net không nằm trong tập test.

## 5.2. Gán nhãn xơ phổi

1.  Chọn 20 ca OSIC có lát mỏng, phủ đủ phổi và **không bị cờ `hu_suspect`** (mục 4.4.1; cờ `lobe_lung_mismatch` không loại ca vì TN3 chỉ dùng mặt nạ phổi); báo cáo số ca OSIC bị loại vì cờ này.

2.  Chia 10 ca huấn luyện / 10 ca test theo bệnh nhân **trước khi gán nhãn**.

3.  Nhóm huấn luyện: VFM gán nhãn trước (MedSAM2 với hộp từ ngưỡng HU trong vùng phổi), rồi chỉnh tay trong 3D Slicer.

4.  Nhóm test: gán nhãn từ đầu trong 3D Slicer, không mở hay dùng mask của VFM làm nháp.

5.  Cả hai nhóm làm trên 10–15 lát cách đều mỗi ca, ghi lại chỉ số lát; quy ước hai lớp (xơ / không xơ).

6.  Ghi tiến độ và người gán vào tệp theo dõi; nếu có bác sĩ hoặc sinh viên y, nhờ kiểm tra lại một phần.

## 5.3. Tiền xử lý và chia dữ liệu

- Resample theo yêu cầu từng mô hình (1 mm cho baseline; theo hướng dẫn của CT-CLIP và MedSAM2).

- Chia theo bệnh nhân; lưu danh sách vào configs/splits/ với seed cố định.

- TN1: chia theo bệnh nhân ~30 ca validation (chọn ngưỡng Verifier) và ~100 ca test.

- TN3: 20 ca, chia 10 huấn luyện / 10 test.

## 5.4. Cấu hình so sánh

**Bảng 5.2. Cấu hình so sánh**

| **Ký hiệu**    | **Mô tả**                                                                     |
|----------------|-------------------------------------------------------------------------------|
| S (Specialist) | Chỉ mô hình chuyên biệt: lungmask, RetinaNet, nnU-Net                         |
| F (Foundation) | Chỉ VFM: MedSAM2 (với hộp từ bộ phát hiện), CT-CLIP, đầu dò few-shot         |
| S+F            | Kết hợp, Verifier hợp nhất                                                    |
| A1             | Một tác tử LLM có toàn bộ công cụ                                             |
| AM             | Đa tác tử đầy đủ (sáu tác tử)                                                 |
| AM−V, AM−C     | Đa tác tử bỏ Verifier, bỏ Critic (nghiên cứu cắt bỏ)                          |

TN1–TN3 so sánh theo trục mô hình (S, F); TN5 so sánh theo trục tác tử (A1, AM, AM−V, AM−C).

## 5.5. Thiết kế các thí nghiệm

| **TN** | **Nội dung** | **Chỉ số** | **RQ** |
|---|---|---|---|
| TN1 | Nốt phổi trên LIDC-IDRI ngoài LUNA16: MedSAM2, hộp RetinaNet, ngưỡng HU + vùng liên thông | Dice; sai số đường kính (mm); precision theo mức tin cậy | RQ1, RQ4 |
| TN2 | Sàng lọc zero-shot bằng CT-CLIP | AUC, độ nhạy, độ đặc hiệu | RQ1 |
| TN3 | Xơ phổi: phương án A, B (k = 5, 10) so với nnU-Net (k = 10) | Dice, sai số % xơ | RQ2 |
| TN5 | Cấy lỗi vào A1, AM, AM−V, AM−C; đo hiệu năng trong cùng lần chạy | Tỉ lệ bắt lỗi theo loại, tỉ lệ báo nhầm, thời gian, VRAM, token | RQ3 |

TN4 (tách thùy bằng VISTA3D) đã bỏ, chuyển thành hướng phát triển; TN6 gộp vào TN5. Số thứ tự TN giữ nguyên.

## 5.6. Thiết kế prompt

- Prompt của từng tác tử lưu trong agents/prompts/\*.md, có phiên bản; mỗi thay đổi đều chạy lại bộ đánh giá.

- Bộ câu prompt cho CT-CLIP lưu trong configs/clip_prompts.yaml; thử 3–5 cách diễn đạt cho mỗi bất thường và báo cáo trung bình.

- System prompt của Writer cấm tự viết số; chỉ dùng placeholder dạng {nodule_1.diameter_mm}.

## 5.7. Giao thức đánh giá chi tiết

### TN1. Phân đoạn và đo nốt phổi

1.  **Bắt buộc loại 888 ca LUNA16** (so SeriesInstanceUID; loại theo bệnh nhân) vì RetinaNet đã huấn luyện trên đó. Dùng 95 ca LIDC-IDRI ngoài LUNA16 đạt tiêu chí (dự kiến ban đầu ~130), chỉ tính nốt từ 3 mm; đường viền đồng thuận ≥ 3/4 bác sĩ làm chuẩn (pylidc). Số ca thực có nốt đủ điều kiện ghi trong kết quả.

2.  Chia theo bệnh nhân 30 validation / 65 test (seed 0, `configs/splits/lidc_tn1.json`; dự kiến ban đầu 30/100; chốt lại ở W2-1). Ngưỡng Verifier chỉ chọn trên validation.

3.  Chạy RetinaNet lấy hộp; ghép hộp với nốt chuẩn theo khoảng cách tâm; chạy MedSAM2 với từng hộp.

4.  Baseline phân đoạn: ngưỡng HU + vùng liên thông lớn nhất trong cùng hộp. Nếu MedSAM2 không hơn baseline này thì VFM không đem lại lợi ích cho bước phân đoạn.

5.  Trần tham chiếu: độ đồng thuận giữa 4 bác sĩ (Dice từng cặp, chênh lệch đường kính).

6.  Tính Dice và sai số tuyệt đối đường kính trung bình (mm) cho hộp RetinaNet, ngưỡng HU và MedSAM2; precision theo mức tin cậy (mục 4.2.3).

> Hạn chế: LUNA16 loại các ca có lát dày hơn 2,5 mm, nên phần LIDC còn lại thiên về ca lát dày; kết quả không đại diện cho CT lát mỏng.
>
> Hạn chế: **chưa loại trừ chồng lấn dữ liệu huấn luyện**. Chưa xác nhận MedSAM2 có huấn luyện trên LIDC-IDRI hay không; nếu có, kết quả TN1 của MedSAM2 không phải đánh giá độc lập.
>
> TODO: hỏi tác giả MedSAM2; đối chiếu thêm Supplementary Table 1 (arXiv 2504.03600).

### TN2. Sàng lọc zero-shot

1.  Lấy khoảng 200 ca từ tập validation của CT-RATE, đảm bảo có đủ ca dương tính và âm tính với nhãn nốt phổi và xơ phổi.

2.  Với mỗi bất thường, dùng 3–5 cặp câu prompt dương/âm; xác suất dương tính là trung bình qua các cặp.

3.  Tính AUC; chọn ngưỡng trên một nửa dữ liệu, báo cáo độ nhạy và độ đặc hiệu trên nửa còn lại.

### TN3. Phân đoạn xơ phổi theo số nhãn

1.  Chia 20 ca OSIC đã gán nhãn thành 10 ca huấn luyện và 10 ca test theo bệnh nhân.

2.  Đầu dò few-shot: k = 5 và k = 10, lặp 3 seed (k = 5 lấy ngẫu nhiên từ nhóm huấn luyện).

3.  nnU-Net: chỉ k = 10, 3 seed, 100 epoch. Lát chưa chỉnh tay mang **ignore label** (khai báo `ignore` trong dataset.json, giá trị 2) nên không tham gia tính loss; mask nháp của VFM ở các lát đó không được dùng làm nhãn. Đầu dò few-shot cũng chỉ học trên các lát đã chỉnh tay (bỏ lát còn mask nháp khỏi loss), để so sánh RQ2 công bằng.

4.  Chạy phương án zero-shot trên tập test (không dùng nhãn huấn luyện).

5.  Dice và phần trăm xơ trên tập test chỉ tính trên các lát đã gán tay (các lát khác không có nhãn chuẩn).

6.  Báo cáo Dice và sai số phần trăm xơ dạng trung bình ± độ lệch chuẩn. Với 10 ca test, chỉ nêu xu hướng, không kết luận ý nghĩa thống kê.

### TN5. Kiến trúc tác tử: cấy lỗi và hiệu năng

1.  Dùng 20–30 ca đầu–cuối. Mỗi ca chạy một lần sạch và một lần cho mỗi loại lỗi cấy.

2.  Loại lỗi cấy, do code chèn với seed cố định: (a) số sai trong bản nháp (đổi giá trị, tráo số giữa hai nốt, sai đơn vị); (b) bỏ sót một nốt giữa bước phát hiện và phân đoạn; (c) xóa một mục bắt buộc.

3.  Cấu hình: A1, AM, AM−V, AM−C. A1 cũng viết số qua placeholder, để khác biệt đến từ kiến trúc chứ không từ cách điền số.

4.  Một lỗi được tính là bắt được khi trước bước bác sĩ duyệt có cờ hoặc lỗi Critic chỉ đúng lỗi đó, hoặc bản nháp cuối không còn lỗi. Báo cáo tỉ lệ bắt theo loại lỗi và tỉ lệ báo nhầm trên lần chạy sạch.

5.  Hiệu năng (TN6 cũ): ghi thời gian từng bước, VRAM tối đa (torch.cuda.max_memory_allocated) và token LLM từ agent_traces; trung vị và khoảng tứ phân vị.

> Hạn chế: lỗi cấy là lỗi do người thiết kế nghĩ ra, không đại diện cho phân phối lỗi thật của LLM. Kiểm tra bằng code bắt được đúng những loại nó được viết để bắt, nên phải phân tích thêm lỗi thật từ các lần chạy sạch.

# PHỤ LỤC A. KẾ HOẠCH THỰC HIỆN 6 TUẦN

| **Tuần** | **Công việc**                                                                                                                    | **Sản phẩm**                         |
|----------|----------------------------------------------------------------------------------------------------------------------------------|--------------------------------------|
| 1        | Khởi tạo repo; tải LUNA16 subset0, 95 ca LIDC-IDRI ngoài LUNA16; đăng ký CT-RATE, OSIC; tiền xử lý; tích hợp RetinaNet; RAG với PDF hướng dẫn | Pipeline nền tảng, baseline nốt, RAG |
| 2        | Tích hợp MedSAM2 (TN1, baseline ngưỡng HU); CT-CLIP trên tập con CT-RATE validation (TN2)                                       | TN1, TN2                             |
| 3        | Gán nhãn 20 ca OSIC (train: chỉnh từ VFM; test: từ đầu); phương án A, B (k = 5, 10) và nnU-Net (k = 10)                                     | TN3                                  |
| 4        | Đồ thị đa tác tử: Supervisor, Vision Orchestrator, Verifier, Guideline, Writer, Critic; Gemini; giao diện Gradio; chế độ demo    | Hệ thống đầu–cuối                    |
| 5        | Docker và chạy trên cloud; TN5 (cấy lỗi, đo hiệu năng); phân tích lỗi                                                           | Bảng kết quả TN5                     |
| 6        | Hoàn thiện báo cáo, slide, video demo; kiểm tra trên laptop                                                                      | Sản phẩm nộp                         |

## Rủi ro và phương án dự phòng

| **Rủi ro**                         | **Phương án**                                                                  |
|------------------------------------|--------------------------------------------------------------------------------|
| VFM không chạy được trên GPU 8 GB  | Giảm cửa sổ trượt, chạy CPU cho tập nhỏ, hoặc thuê GPU cloud cho thí nghiệm đó |
| CT-RATE quá lớn                    | Chỉ tải tập con validation, ghi rõ số ca                                       |
| VFM zero-shot kém với xơ phổi      | Phân tích nguyên nhân như một kết quả, tập trung phương án few-shot            |
| Xung đột thư viện giữa các VFM     | Mỗi VFM một môi trường, chạy như MCP server riêng                              |
| Chậm gán nhãn                      | Giữ hai lớp; giảm số lát chỉnh tay ở nhóm huấn luyện, giữ kỹ tập test         |
| Mạng hoặc cloud lỗi khi trình diễn | Chế độ demo trên laptop và video quay sẵn                                      |

## Hướng phát triển

- Tách thùy bằng VISTA3D và so với lungmask (TN4 cũ); thêm quy tắc Verifier về đồng thuận thùy.

# PHỤ LỤC B. CẤU TRÚC MÃ NGUỒN

> lung-vfm-agents/
>
> ├── CLAUDE.md README.md pyproject.toml docker-compose.yml
>
> ├── docs/design.md
>
> ├── configs/ \# default.yaml, clip_prompts.yaml, splits/
>
> ├── data/ \# script tải dữ liệu + README (không commit dữ liệu)
>
> ├── src/lungvfm/
>
> │ ├── io/ \# đọc DICOM/MHD/NIfTI, ẩn danh
>
> │ ├── preprocess/ \# resample, cửa sổ HU, lungmask
>
> │ ├── models/ \# retinanet.py, medsam2.py, ct_clip.py, vista3d.py, fewshot.py, nnunet.py
>
> │ ├── verify/ \# compare_findings, quy tắc Verifier
>
> │ ├── rag/ \# ingest PDF, BM25, vector, RRF, reranker
>
> │ ├── agents/ \# graph.py, state.py, từng tác tử, prompts/\*.md
>
> │ ├── mcp_server/ \# đóng gói công cụ
>
> │ ├── api/ \# FastAPI
>
> │ └── ui/ \# Gradio, chế độ demo
>
> ├── eval/ \# TN1, TN2, TN3, TN5, results/
>
> ├── scripts/ \# check_gpu, export_demo, train\_\*
>
> └── tests/

# PHỤ LỤC C. HƯỚNG DẪN CÀI ĐẶT VÀ CHẠY

1.  Cài WSL2 Ubuntu, driver NVIDIA mới nhất trên Windows, Docker Desktop (bật tích hợp WSL2).

2.  Cài uv; clone repo; chạy uv sync để cài thư viện (PyTorch bản CUDA 12.8).

3.  Sao chép .env.example thành .env, điền khóa Gemini API và đường dẫn dữ liệu.

4.  Chạy scripts/check_gpu.py để kiểm tra GPU; chạy pytest để kiểm tra mã nguồn.

5.  Tải dữ liệu bằng các script trong data/; chạy tiền xử lý; chạy giao diện Gradio.

6.  Trên máy không có GPU mạnh: giải nén gói demo_cases và bật DEMO_MODE=1.
