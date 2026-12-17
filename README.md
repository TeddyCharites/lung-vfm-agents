# lung-vfm-agents

Hệ đa tác tử kết hợp **Vision Foundation Models** để phân tích ảnh CT phổi: phát hiện, phân đoạn và đo **nốt
phổi**; phát hiện và định lượng **xơ phổi**; soạn báo cáo nháp có trích dẫn hướng dẫn lâm sàng và **bác sĩ
duyệt bắt buộc**.

> Công cụ nghiên cứu, không dùng để chẩn đoán.

## Thành phần chính

- **VFM:** MedSAM2, CT-CLIP, bộ trích đặc trưng 3D + đầu dò few-shot
- **Baseline:** RetinaNet 3D (MONAI), nnU-Net v2, lungmask
- **Tác tử (LangGraph):** Supervisor, Vision Orchestrator, Verifier, Guideline, Writer, Critic
- **Khác:** MCP, RAG (BM25 + bge-m3 + RRF + reranker), FastAPI, Gradio

Chi tiết thiết kế: [`docs/design.md`](docs/design.md).

## Trạng thái hiện tại

Mới là **bản khung đầu–cuối trên CT tổng hợp**; chưa chạy được trên ảnh CT thật (mọi công cụ trả
`model_unavailable`).

| Thành phần | Trạng thái |
|---|---|
| CT-CLIP, RetinaNet, MedSAM2, tách thùy, xơ phổi | **Stub**: đọc đáp án của ca tổng hợp; không có điểm tin cậy hay xác suất |
| Đo đường kính, thể tích, HU, IoU từ mask | Thật (code), đầu vào đang là mask giả lập |
| Verifier (quy tắc nốt, thùy, sàng lọc) | Thật; ngưỡng chưa chọn trên validation |
| Critic lớp 1 (số, đơn vị, mục, cờ, câu chẩn đoán) | Thật |
| Writer, Critic bằng LLM | **FakeLLM** (khuôn cố định); Gemini chưa có |
| Đồ thị LangGraph, bước bác sĩ duyệt, giao diện Gradio | Thật (lưu trạng thái trong RAM) |
| Đọc DICOM và ẩn danh, tiền xử lý | Chưa có |
| RAG hướng dẫn, MCP server, API, CSDL, chế độ demo tính sẵn | Chưa có |
| Số liệu thí nghiệm | Chưa có |

## Cài đặt (WSL2 Ubuntu)

```bash
git clone https://github.com/<user>/lung-vfm-agents.git && cd lung-vfm-agents
uv sync
cp .env.example .env        # điền GEMINI_API_KEY, DATA_DIR=~/datasets
uv run python scripts/check_gpu.py
uv run pytest -q
```

## Chạy

```bash
uv run python -m lungvfm.ui.app   # giao diện (chạy trên ca tổng hợp)
```

## Dữ liệu (không kèm trong repo)

LUNA16, LIDC-IDRI (TCIA), CT-RATE (Hugging Face), OSIC (Kaggle); hướng dẫn Lung-RADS v2026 (ACR), Fleischner 2017,
IPF 2022. Xem `data/README.md` để tải. Tuân thủ điều khoản của từng nguồn.

## Mô hình và giấy phép

Ghi rõ nguồn, phiên bản và giấy phép của MedSAM2, CT-CLIP, MONAI bundle, lungmask,
nnU-Net trong mục này khi tích hợp.

Mã nguồn: giấy phép MIT (xem [`LICENSE`](LICENSE)); mô hình và dữ liệu bên thứ ba giữ giấy phép riêng.
