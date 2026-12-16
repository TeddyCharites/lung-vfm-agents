# lung-vfm-agents

Hệ đa tác tử kết hợp **Vision Foundation Models** để phân tích ảnh CT phổi: phát hiện, phân đoạn và đo **nốt
phổi**; phát hiện và định lượng **xơ phổi**; soạn báo cáo nháp có trích dẫn hướng dẫn lâm sàng và **bác sĩ
duyệt bắt buộc**.

> Công cụ nghiên cứu, không dùng để chẩn đoán.

## Thành phần chính

- **VFM:** MedSAM2, CT-CLIP, VISTA3D, bộ trích đặc trưng 3D + đầu dò few-shot
- **Baseline:** RetinaNet 3D (MONAI), nnU-Net v2, lungmask
- **Tác tử (LangGraph):** Supervisor, Vision Orchestrator, Verifier, Guideline, Writer, Critic
- **Khác:** MCP, RAG (BM25 + bge-m3 + RRF + reranker), FastAPI, Gradio

Chi tiết thiết kế: [`docs/design.md`](docs/design.md).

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
uv run python -m lungvfm.ui.app              # giao diện
DEMO_MODE=1 uv run python -m lungvfm.ui.app  # chế độ demo (đọc kết quả tính sẵn)
```

## Dữ liệu (không kèm trong repo)

LUNA16, LIDC-IDRI (TCIA), CT-RATE (Hugging Face), OSIC (Kaggle); hướng dẫn Lung-RADS (ACR), Fleischner 2017,
IPF 2022. Xem `data/README.md` để tải. Tuân thủ điều khoản của từng nguồn.

## Mô hình và giấy phép

Ghi rõ nguồn, phiên bản và giấy phép của MedSAM2, VISTA3D (chỉ nghiên cứu), CT-CLIP, MONAI bundle, lungmask,
nnU-Net trong mục này khi tích hợp.
