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

Luồng đầu–cuối chạy trên CT tổng hợp (stub) và đã chạy thử một ca LIDC thật với các mô hình thật (trừ xơ
phổi). Ca tổng hợp được nhận biết bằng cờ ghi trong header NIfTI (`lungvfm:synthetic=true`); chỉ ca có cờ
này mới dùng stub.

| Thành phần | Trạng thái |
|---|---|
| RetinaNet (phát hiện nốt) | Thật trên ảnh không có cờ tổng hợp; ngưỡng điểm 0.95 chọn trên LIDC validation |
| MedSAM2 (phân đoạn nốt) | Thật; kết quả TN1 ở `eval/results/tn1.md` (kết quả sơ bộ). Ca tổng hợp vẫn dùng stub |
| CT-CLIP (sàng lọc) | Đã chạy trọng số thật trên 200 ca CT-RATE (`eval/results/tn2.md`, kết quả âm tính): AUC nốt không hơn ngẫu nhiên. Ca tổng hợp vẫn dùng stub |
| Tách thùy, xơ phổi | Thùy: lungmask thật. Xơ: chưa huấn luyện, trả `model_unavailable` (ca tổng hợp dùng stub) |
| Đo đường kính, thể tích, HU, IoU từ mask | Thật (code), đầu vào là mask MedSAM2 (ca tổng hợp: mask giả lập) |
| Verifier (quy tắc nốt, thùy, sàng lọc) | Thật (nhất quán mask–hộp, thùy); CT-CLIP không dùng để đối chiếu nốt; luật HU/hình thái thêm sau TN1: mức "cao" không chính xác hơn "trung bình" (`eval/results/tn1_levels.md`); quy tắc xơ chưa cài |
| Critic lớp 1 (số, đơn vị, mục, cờ, câu chẩn đoán) | Thật |
| Writer, Critic bằng LLM | Mặc định LLM giả; có Gemini (`LLM_MODE=gemini`), dịch vụ đang chập chờn |
| Đồ thị LangGraph, bước bác sĩ duyệt, giao diện Gradio | Thật (lưu trạng thái trong SQLite) |
| Đọc DICOM và ẩn danh, tiền xử lý | Thật (CLI `lungvfm.preprocess.run`), chưa nối vào giao diện |
| RAG hướng dẫn lâm sàng | Thật; đáp án đánh giá do AI soạn và AI đối chiếu, sinh viên chưa kiểm tra |
| MCP server, API, CSDL, chế độ demo tính sẵn | Có; chưa thử trên trình duyệt với ca thật |
| Số liệu thí nghiệm | RAG, TN1, TN2 trong `eval/results/` (TN1 sơ bộ); TN3, TN5 chưa có |

## Cài đặt (WSL2 Ubuntu)

```bash
git clone https://github.com/<user>/lung-vfm-agents.git && cd lung-vfm-agents
uv sync
cp .env.example .env        # điền GEMINI_API_KEY, DATA_DIR=~/datasets
uv run python scripts/check_gpu.py
uv run python scripts/download_retinanet.py   # trọng số RetinaNet (84 MB) vào $DATA_DIR/models
uv run python scripts/download_medsam2.py     # code (commit ghim) và trọng số MedSAM2 (156 MB)
uv run python scripts/download_ct_clip.py     # CT-CLIP (1.8 GB; cần chấp nhận điều khoản CT-RATE trên HF)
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

- **Tìm hướng dẫn (RAG):** [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) (MIT) để nhúng vector và
  [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/BAAI/bge-reranker-v2-m3) (Apache 2.0) để sắp xếp lại, ghim commit trong
  `lungvfm.rag.retriever`. PDF Lung-RADS (ACR), Fleischner (Radiology), IPF/PPF (ATS/ERS/JRS/ALAT) có bản quyền, chỉ dùng
  cục bộ để tìm và trích dẫn, không có trong repo.
- **RetinaNet 3D:** MONAI bundle [`lung_nodule_ct_detection`](https://huggingface.co/MONAI/lung_nodule_ct_detection)
  0.6.11 (commit `5d768f48`), Apache 2.0; huấn luyện trên LUNA16 (CC BY 4.0).
- **Đánh giá FROC:** `annotations_excluded.csv` và quy tắc ghép nốt từ gói `evaluationScript.zip` của LUNA16
  ([Zenodo 3723295](https://zenodo.org/records/3723295), CC BY 4.0).

- **MedSAM2:** [bowang-lab/MedSAM2](https://github.com/bowang-lab/MedSAM2) (commit `332f30d4`, Apache 2.0); trọng số
  `MedSAM2_latest.pt` từ [`wanglab/MedSAM2`](https://huggingface.co/wanglab/MedSAM2) (revision `e4a6f35e`, CC BY-SA 4.0).
  Code được nạp từ `$DATA_DIR/models/medsam2/src`, không cài vào môi trường.

- **CT-CLIP:** [ibrahimethemhamamci/CT-CLIP](https://github.com/ibrahimethemhamamci/CT-CLIP) (commit `a2a155c6`), trọng số
  `CT-CLIP_v2.pt` trong bộ [CT-RATE](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE) (revision `7d13bc33`),
  CC BY-NC-SA 4.0 (chỉ nghiên cứu, không phân phối lại). Bộ mã hóa văn bản:
  [`microsoft/BiomedVLP-CXR-BERT-specialized`](https://huggingface.co/microsoft/BiomedVLP-CXR-BERT-specialized) (MIT).
  Trích dẫn: Hamamci et al., CT-RATE / CT-CLIP (arXiv 2403.17834).

Ghi thêm nguồn, phiên bản và giấy phép của lungmask, nnU-Net khi tích hợp.

Mã nguồn: giấy phép MIT (xem [`LICENSE`](LICENSE)); mô hình và dữ liệu bên thứ ba giữ giấy phép riêng.
