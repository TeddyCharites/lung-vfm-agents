# docs/design.md — Thiết kế hệ thống lung-vfm-agents

> Trích từ báo cáo `Bao_cao_NCKH_VFM_da_tac_tu_CT_phoi.docx` (Chương 3–5 và Phụ lục), dùng cho Claude Code.
> Đây là nguồn thiết kế chính. Khi thiết kế thay đổi, sửa file này trước, sau đó cập nhật báo cáo Word.

## Tóm tắt đề tài

- **Đề tài:** Nghiên cứu mô hình đa tác tử kết hợp Vision Foundation Models trong phân tích hình ảnh CT phổi.
- **Bài toán:** nốt phổi (phát hiện, phân đoạn, đo) và xơ phổi (phát hiện, phân đoạn, % thể tích).
- **VFM:** MedSAM2 (phân đoạn theo prompt hộp), CT-CLIP (zero-shot), VISTA3D (tách thùy, nếu kịp), bộ trích đặc trưng 3D + đầu dò few-shot.
- **Baseline:** RetinaNet 3D (MONAI bundle `lung_nodule_ct_detection`), nnU-Net v2, lungmask.
- **Tác tử (LangGraph):** supervisor → vision_orchestrator → verifier → guideline → writer ⇄ critic → human_review.
- **Câu hỏi nghiên cứu:** RQ1 VFM vs chuyên biệt; RQ2 hiệu quả khi ít nhãn (k=5,10); RQ3 đa tác tử vs một tác tử; RQ4 Verifier bắt lỗi.
- **Thí nghiệm:** TN1 nốt (LIDC-IDRI), TN2 CT-CLIP (CT-RATE validation), TN3 xơ (OSIC, k=5/10), TN4 thùy (nếu kịp), TN5 kiến trúc tác tử, TN6 hiệu năng.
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
  VO -. MCP .-> MS[MedSAM2] & VI[VISTA3D] & CC[CT-CLIP] & FS["Trích đặc trưng + đầu dò few-shot"]
  VO -. MCP .-> PP["preprocess + lungmask"] & RN["RetinaNet 3D (MONAI)"] & NN["nnU-Net"]
  GL -. MCP .-> RAG[Hybrid RAG]
```

*Hình 4.1. Kiến trúc hệ đa tác tử điều phối Vision Foundation Models*

**Nguyên tắc thiết kế:**

- **VFM và baseline là công cụ ngang hàng.** Tác tử không gắn chặt với mô hình nào; cấu hình thí nghiệm quyết định dùng nhóm nào.

- **Prompt cho VFM do code tạo, LLM chỉ chọn chiến lược.** Ví dụ hộp prompt cho MedSAM2 lấy từ bộ phát hiện, LLM không tự đặt tọa độ.

- **Số liệu chỉ đến từ công cụ.** LLM không ước lượng kích thước hay phần trăm xơ.

- **Mỗi phát hiện có độ chắc chắn** do Verifier tính từ mức đồng thuận giữa các mô hình.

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

Khi thiếu xác suất sàng lọc (CT-CLIP không sẵn sàng hoặc lỗi), Verifier gắn cờ cấp ca và không ghi độ chắc chắn “cao”. Chiều ngược của quy tắc sàng lọc (xác suất nốt ≥ \[0,70\] nhưng không có nốt đạt kích thước đối chiếu) cũng là cờ cấp ca. Khi bác sĩ duyệt, bản duyệt bắt buộc còn dòng “cần bác sĩ duyệt” (và nhãn “DỮ LIỆU MÔ PHỎNG” nếu có), nếu thiếu thì từ chối duyệt; cờ bị bỏ được ghi lại.

Khi đầu vào đến từ công cụ giả lập (status = stub), Verifier vẫn chạy các quy tắc để gắn cờ nhưng ghi độ chắc chắn là “chưa đánh giá” (not_assessed), vì đồng thuận giữa các stub không phản ánh độ tin cậy.

**Bảng 4.2. Quy tắc của Verifier**

| **Tình huống**                         | **Cách đo đồng thuận**                                              | **Kết luận**                                 |
|----------------------------------------|---------------------------------------------------------------------|----------------------------------------------|
| Nốt: mask MedSAM2 so với hộp RetinaNet | Tỉ lệ thể tích mask nằm trong hộp; đường kính từ mask so với từ hộp | Lệch \> \[30\]% → cờ “cần xem lại”           |
| Nốt: CT-CLIP so với bộ phát hiện       | CT-CLIP xác suất thấp nhưng có nốt ≥ 6 mm, hoặc ngược lại           | Cờ “mâu thuẫn sàng lọc”                      |
| Thùy phổi: VISTA3D so với lungmask     | Dice từng thùy                                                      | Dice \< \[0,85\] → cờ, thùy ghi “không chắc” |
| Xơ: VFM so với baseline                | Chênh lệch phần trăm xơ; Dice giữa hai mask                         | Chênh \> \[5\] điểm % → cờ                   |
| Xơ: CT-CLIP so với phần trăm xơ        | CT-CLIP âm tính nhưng % xơ cao, hoặc ngược lại                      | Cờ “mâu thuẫn sàng lọc”                      |

Các ngưỡng trong ngoặc vuông được chọn trên tập validation và báo cáo trong Chương 6. Giả mã tính độ chắc chắn cho một nốt:

> def nodule_confidence(nodule, screening, thresholds):
>
> flags = \[\]
>
> if nodule.mask_box_diameter_gap \> thresholds.diameter_gap: \# ví dụ 0.30
>
> flags.append('mask_box_disagree')
>
> if nodule.diameter_mm \>= 6 and screening.p_nodule \< thresholds.clip_low:
>
> flags.append('screening_conflict')
>
> if nodule.lobe == 'unknown':
>
> flags.append('lobe_uncertain')
>
> level = 'high' if not flags else ('medium' if len(flags) == 1 else 'low')
>
> return level, flags

### 4.2.4. Guideline, Writer và Critic

**Guideline** tạo truy vấn từ phát hiện (ví dụ “nốt đặc 8 mm CT sàng lọc nền”), gọi RAG và trả khuyến nghị kèm trích dẫn \[tài liệu, mục, trang\]. **Writer** soạn báo cáo theo khuôn cố định gồm Kỹ thuật, Kết quả nốt phổi, Kết quả xơ phổi, Nhận định, Khuyến nghị, Cờ không chắc chắn và Giới hạn; mọi con số được điền qua placeholder từ JSON. **Critic** gồm hai lớp: lớp 1 bằng code trích mọi con số trong báo cáo và so với JSON (sai lệch cho phép ±0,1); lớp 2 bằng LLM chấm theo danh sách tiêu chí (khuyến nghị có trích dẫn, không khẳng định chẩn đoán, có mục giới hạn). Writer được sửa tối đa hai vòng. Báo cáo không dùng dấu phân cách hàng nghìn; gặp dạng như 1.436,8 thì Critic và bước duyệt cảnh báo yêu cầu viết lại.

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
| segment_lobes_vfm       | VISTA3D                   | Ảnh + lớp thùy                     | Mask 5 thùy              | Có thể cần cloud     |
| segment_fibrosis_vfm    | MedSAM2 / đầu dò few-shot | Ảnh + vùng nghi ngờ hoặc đặc trưng | Mask xơ, % xơ            | Tùy phương án        |
| segment_fibrosis_nnunet | nnU-Net                   | Ảnh                                | Mask xơ, % xơ            | Huấn luyện qua đêm   |
| compare_findings        | Code                      | Đầu ra nhiều mô hình               | Đồng thuận, cờ           | CPU                  |
| search_guidelines       | Hybrid RAG                | Truy vấn                           | Đoạn + trích dẫn         | CPU                  |

### 4.4.1. Tiền xử lý

1.  Đọc DICOM bằng SimpleITK hoặc pydicom; xóa các thẻ định danh theo danh sách cơ bản của chuẩn DICOM PS3.15; ghi cờ anonymized chỉ khi bước này thực sự chạy.

2.  Lưu ảnh HU gốc đã resample (không cắt cửa sổ) để mỗi mô hình tự áp cửa sổ và chuẩn hóa riêng.

3.  Tách phổi và năm thùy bằng lungmask; nếu không tách được thùy, ghi thùy là “không xác định” thay vì đoán.

4.  Lưu ảnh và mask dạng NIfTI cùng tệp JSON metadata (spacing, thể tích phổi).

### 4.4.2. Luồng nốt phổi

RetinaNet đề xuất các hộp 3D kèm điểm tin cậy. Với mỗi hộp, code lấy lát giữa và hộp 2D tương ứng làm prompt cho MedSAM2; MedSAM2 lan truyền ra mask 3D. Từ mask tính đường kính trục dài, đường kính trung bình hai trục, thể tích, HU trung bình và thùy (giao với mask thùy). Phương án so sánh là đường kính ước lượng trực tiếp từ hộp RetinaNet, đối chiếu với đường viền của bác sĩ trong LIDC-IDRI.

### 4.4.3. Luồng xơ phổi

| **Phương án**          | **Cách làm**                                                                                                 | **Số nhãn cần** |
|------------------------|--------------------------------------------------------------------------------------------------------------|-----------------|
| A. Zero-shot có gợi ý  | Lấy vùng nghi ngờ trong phổi theo ngưỡng HU ở đáy và dưới màng phổi → hộp prompt cho MedSAM2 → hợp nhất mask | 0               |
| B. Few-shot đầu dò nhẹ | Đặc trưng từ bộ trích đặc trưng 3D (đóng băng) + decoder nhỏ huấn luyện trên k ca                            | k = 5, 10       |
| Baseline               | nnU-Net huấn luyện trên cùng k ca                                                                            | k = 5, 10       |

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
> "volume_mm3": 289.0, "mean_hu": -35.0, "lobe": "RUL", "detector_score": 0.91}
>
> \],
>
> "warnings": \[\]
>
> }
>
> Số liệu trong ví dụ chỉ minh họa định dạng. Khi mô hình chưa sẵn sàng, công cụ trả status = model_unavailable và danh sách rỗng.
>
> status = stub chỉ dùng cho bản demo khung: công cụ suy kết quả từ đáp án đã biết của ca CT tổng hợp, không có điểm tin cậy hay xác suất; giao diện và báo cáo phải ghi “DỮ LIỆU MÔ PHỎNG”.

## 4.5. Thiết kế hệ RAG

- **Nguồn:** PDF chính thức của Lung-RADS (ACR), hướng dẫn Fleischner 2017, hướng dẫn IPF 2022 (ATS/ERS/JRS/ALAT).

- **Chia đoạn:** theo mục và bảng, 300–600 token, chồng lấp 10–15%; metadata gồm tên tài liệu, phiên bản, tiêu đề mục, số trang thật.

- **Truy xuất:** BM25 kết hợp vector bge-m3, gộp RRF (k = 60), sắp xếp lại bằng bge-reranker-v2-m3, giữ 3–5 đoạn.

- **Trả lời:** bắt buộc trích dẫn; không có đoạn phù hợp thì trả lời không tìm thấy.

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

## 4.10. Công nghệ và hạ tầng

| **Nhóm**          | **Công nghệ**                                                                                                  |
|-------------------|----------------------------------------------------------------------------------------------------------------|
| Học sâu, ảnh y tế | Python 3.11, PyTorch (CUDA 12.8), MONAI, nnU-Net v2, SimpleITK, pydicom, lungmask                              |
| VFM               | MedSAM2, VISTA3D (MONAI bundle), CT-CLIP, \[bộ trích đặc trưng đã chọn\]                                       |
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
| GPU cloud (RunPod) | Mẫu PyTorch 2.8 CUDA 12.8; RTX A5000 24 GB hoặc A40 48 GB; ổ lưu trữ bền | Chạy CT-CLIP, VISTA3D trên nhiều ca; máy chạy demo khi thuyết trình               |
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
| LIDC-IDRI            | 1.018 ca CT, đường viền nốt của 4 bác sĩ | \[50\] ca có nốt         | TN1 phân đoạn và đo nốt      |
| CT-RATE (validation) | CT ngực kèm 18 nhãn bất thường           | \[~200\] ca              | TN2 sàng lọc zero-shot       |
| OSIC                 | CT bệnh nhân xơ phổi kèm FVC             | \[25–30\] ca tự gán nhãn | TN3 phân đoạn xơ             |
| Bộ đầu–cuối          | Lấy từ LIDC và CT-RATE                   | \[20–30\] ca             | TN5 kiến trúc tác tử         |
| Hướng dẫn            | PDF Lung-RADS, Fleischner, IPF           | 3 tài liệu               | RAG                          |

> Tránh rò rỉ dữ liệu: RetinaNet (MONAI) đã huấn luyện trên LUNA16 nên không đánh giá trên LUNA16; CT-CLIP huấn luyện trên tập train của CT-RATE nên chỉ dùng tập validation; các ca dùng huấn luyện đầu dò few-shot và nnU-Net không nằm trong tập test.

## 5.2. Gán nhãn xơ phổi

1.  Chọn 25–30 ca OSIC có lát mỏng và phủ đủ phổi.

2.  Tạo mask nháp bằng ngưỡng HU trong vùng phổi hoặc bằng MedSAM2.

3.  Sửa tay trong 3D Slicer trên 10–15 lát cách đều mỗi ca; quy ước hai lớp (xơ / không xơ), tách lớp chi tiết nếu kịp.

4.  Ghi tiến độ và người gán vào tệp theo dõi; nếu có bác sĩ hoặc sinh viên y, nhờ kiểm tra lại một phần.

## 5.3. Tiền xử lý và chia dữ liệu

- Resample theo yêu cầu từng mô hình (1 mm cho baseline; theo cấu hình bundle cho VISTA3D; theo hướng dẫn của CT-CLIP và MedSAM2).

- Chia theo bệnh nhân; lưu danh sách vào configs/splits/ với seed cố định.

- TN3: 10 ca làm nhóm huấn luyện (lấy ngẫu nhiên 5 hoặc 10), 15–20 ca làm tập test; lặp 3 lần với seed khác nhau.

## 5.4. Cấu hình so sánh

**Bảng 5.2. Cấu hình so sánh**

| **Ký hiệu**    | **Mô tả**                                                                     |
|----------------|-------------------------------------------------------------------------------|
| S (Specialist) | Chỉ mô hình chuyên biệt: lungmask, RetinaNet, nnU-Net                         |
| F (Foundation) | Chỉ VFM: VISTA3D, MedSAM2 (với hộp từ bộ phát hiện), CT-CLIP, đầu dò few-shot |
| S+F            | Kết hợp, Verifier hợp nhất                                                    |
| A1             | Một tác tử LLM có toàn bộ công cụ                                             |
| AM             | Đa tác tử đầy đủ (sáu tác tử)                                                 |
| AM−V, AM−C     | Đa tác tử bỏ Verifier, bỏ Critic (nghiên cứu cắt bỏ)                          |

## 5.5. Thiết kế các thí nghiệm

| **TN** | **Nội dung**                                                       | **Chỉ số**                                                   | **RQ**   |
|--------|--------------------------------------------------------------------|--------------------------------------------------------------|----------|
| TN1    | Nốt phổi: RetinaNet + MedSAM2 so với hộp RetinaNet, trên LIDC-IDRI | Dice; sai số đường kính (mm); FROC kiểm tra pipeline         | RQ1      |
| TN2    | Sàng lọc zero-shot bằng CT-CLIP                                    | AUC, độ nhạy, độ đặc hiệu                                    | RQ1      |
| TN3    | Xơ phổi: phương án A, B so với nnU-Net ở k = 5, 10                 | Dice, sai số % xơ                                            | RQ2      |
| TN4    | Tách thùy: VISTA3D so với lungmask (nếu kịp)                       | Dice từng thùy, thời gian, VRAM                              | RQ1      |
| TN5    | S, F, S+F × A1, AM, AM−V, AM−C                                     | Số liệu khớp, khuyến nghị đúng, cờ bắt đúng lỗi, cờ báo nhầm | RQ3, RQ4 |
| TN6    | Hiệu năng vận hành                                                 | Thời gian mỗi ca, VRAM tối đa, token                         | —        |

## 5.6. Thiết kế prompt

- Prompt của từng tác tử lưu trong agents/prompts/\*.md, có phiên bản; mỗi thay đổi đều chạy lại bộ đánh giá.

- Bộ câu prompt cho CT-CLIP lưu trong configs/clip_prompts.yaml; thử 3–5 cách diễn đạt cho mỗi bất thường và báo cáo trung bình.

- System prompt của Writer cấm tự viết số; chỉ dùng placeholder dạng {nodule_1.diameter_mm}.

## 5.7. Giao thức đánh giá chi tiết

### TN1. Phân đoạn và đo nốt phổi

1.  Chọn 50 ca LIDC-IDRI có nốt từ 3 mm trở lên, ưu tiên các ca nằm ngoài LUNA16; lấy đường viền đồng thuận của ít nhất 3 trong 4 bác sĩ làm chuẩn (đọc bằng pylidc).

2.  Chạy RetinaNet lấy hộp; ghép hộp với nốt chuẩn theo khoảng cách tâm.

3.  Với mỗi nốt được ghép, chạy MedSAM2 với hộp tương ứng; tính Dice giữa mask và đường viền chuẩn.

4.  Tính sai số tuyệt đối của đường kính trung bình theo mm cho hai cách: từ hộp RetinaNet và từ mask MedSAM2.

### TN2. Sàng lọc zero-shot

1.  Lấy khoảng 200 ca từ tập validation của CT-RATE, đảm bảo có đủ ca dương tính và âm tính với nhãn nốt phổi và xơ phổi.

2.  Với mỗi bất thường, dùng 3–5 cặp câu prompt dương/âm; xác suất dương tính là trung bình qua các cặp.

3.  Tính AUC; chọn ngưỡng trên một nửa dữ liệu, báo cáo độ nhạy và độ đặc hiệu trên nửa còn lại.

### TN3. Phân đoạn xơ phổi theo số nhãn

1.  Chia 25–30 ca OSIC đã gán nhãn thành nhóm huấn luyện 10 ca và tập test 15–20 ca theo bệnh nhân.

2.  Với k = 5 và k = 10, lấy ngẫu nhiên k ca từ nhóm huấn luyện; huấn luyện đầu dò few-shot và nnU-Net trên đúng k ca đó; lặp 3 lần với seed khác nhau.

3.  Chạy phương án zero-shot trên tập test (không dùng nhãn huấn luyện).

4.  Báo cáo Dice và sai số phần trăm xơ trên tập test dưới dạng trung bình ± độ lệch chuẩn.

### TN4. Tách thùy phổi (nếu kịp)

Chạy VISTA3D và lungmask trên 20 ca; do không có nhãn thùy chuẩn, báo cáo mức đồng thuận (Dice) giữa hai mô hình, kèm kiểm tra bằng mắt một số ca, thời gian và VRAM.

### TN5. Kiến trúc tác tử

1.  Dùng 20–30 ca đầu–cuối có thông tin chuẩn từ nhãn LIDC-IDRI và CT-RATE; với mỗi ca viết sẵn danh sách phát hiện chuẩn và khuyến nghị kỳ vọng theo hướng dẫn.

2.  Chạy các cấu hình S, F, S+F với A1, AM, AM−V, AM−C.

3.  Tính tỉ lệ số liệu trong báo cáo khớp đầu ra công cụ (tự động), tỉ lệ khuyến nghị đúng (LLM chấm theo tiêu chí, kiểm tra lại thủ công một phần).

4.  Với Verifier: một ca được coi là có lỗi khi mô hình sai so với chuẩn; tính tỉ lệ ca lỗi được gắn cờ và tỉ lệ ca đúng bị gắn cờ nhầm.

### TN6. Hiệu năng vận hành

Ghi thời gian từng bước, VRAM tối đa (torch.cuda.max_memory_allocated) và số token LLM cho mỗi ca từ nhật ký agent_traces; báo cáo trung vị và khoảng tứ phân vị trên GPU 8 GB và GPU cloud.


# PHỤ LỤC A. KẾ HOẠCH THỰC HIỆN 6 TUẦN

| **Tuần** | **Công việc**                                                                                                                    | **Sản phẩm**                         |
|----------|----------------------------------------------------------------------------------------------------------------------------------|--------------------------------------|
| 1        | Khởi tạo repo; tải LUNA16 subset0, 50 ca LIDC-IDRI; đăng ký CT-RATE, OSIC; tiền xử lý; tích hợp RetinaNet; RAG với PDF hướng dẫn | Pipeline nền tảng, baseline nốt, RAG |
| 2        | Tích hợp MedSAM2 (TN1); CT-CLIP trên tập con CT-RATE validation (TN2)                                                            | TN1, TN2                             |
| 3        | Gán nhãn 25–30 ca OSIC; phương án A, B và nnU-Net ở k = 5, 10                                                                    | TN3                                  |
| 4        | Đồ thị đa tác tử: Supervisor, Vision Orchestrator, Verifier, Guideline, Writer, Critic; Gemini; giao diện Gradio; chế độ demo    | Hệ thống đầu–cuối                    |
| 5        | Docker và chạy trên cloud; TN5, TN6, TN4 nếu kịp; phân tích lỗi                                                                  | Bảng 6.1–6.5                         |
| 6        | Hoàn thiện báo cáo, slide, video demo; kiểm tra trên laptop                                                                      | Sản phẩm nộp                         |

## Rủi ro và phương án dự phòng

| **Rủi ro**                         | **Phương án**                                                                  |
|------------------------------------|--------------------------------------------------------------------------------|
| VFM không chạy được trên GPU 8 GB  | Giảm cửa sổ trượt, chạy CPU cho tập nhỏ, hoặc thuê GPU cloud cho thí nghiệm đó |
| CT-RATE quá lớn                    | Chỉ tải tập con validation, ghi rõ số ca                                       |
| VFM zero-shot kém với xơ phổi      | Phân tích nguyên nhân như một kết quả, tập trung phương án few-shot            |
| Xung đột thư viện giữa các VFM     | Mỗi VFM một môi trường, chạy như MCP server riêng                              |
| Chậm gán nhãn                      | Giữ hai lớp, chỉ k = 5                                                         |
| Mạng hoặc cloud lỗi khi trình diễn | Chế độ demo trên laptop và video quay sẵn                                      |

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
> ├── eval/ \# TN1–TN6, results/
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
