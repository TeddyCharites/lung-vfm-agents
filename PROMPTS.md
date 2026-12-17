# PROMPTS.md — Xây dựng lung-vfm-agents từ đầu bằng Claude Code (6 tuần)

Bộ prompt đi theo đúng kế hoạch 6 tuần trong `docs/design.md` (Phụ lục A). Mỗi bước có mã (W1-1 … W6-3)
khớp với mục "Tiến độ" trong `CLAUDE.md`.

## Cách dùng

- Làm **theo thứ tự**, mỗi lần **một prompt**. Claude Code luôn **lập kế hoạch trước**; đọc kế hoạch rồi mới
  trả lời "OK, làm đi".
- **Bạn tự làm:** việc Claude Code không làm thay được (đăng nhập, đồng ý điều khoản, gán nhãn, chạy lệnh dài
  trong `tmux`).
- **Xong khi:** điều kiện để chuyển bước. Chưa đạt thì dán lỗi cho Claude Code sửa.
- Xong mỗi bước: chạy test → commit → nhắn "Đánh dấu <mã bước> xong trong CLAUDE.md".
- Gõ `/clear` khi sang **tuần mới**.
- **Lệnh tắt có sẵn** (thư mục `.claude/`): `/next-step` mở bước tiếp theo, `/check` chạy test + soát luật, `/done W1-1`
  đóng bước, `/tn-report TN1` soát và viết kết quả thí nghiệm. Có thể dùng thay cho việc copy prompt.

Mẫu câu dùng lại:

```text
Chạy lại toàn bộ test, sửa lỗi nếu có, tóm tắt thay đổi bằng tiếng Việt và đề xuất commit message.
```

```text
Tôi chạy lệnh dưới đây và bị lỗi. Tìm nguyên nhân gốc, giải thích ngắn, rồi sửa:
[dán lệnh + toàn bộ traceback]
```

---

## BƯỚC 0 — Chuẩn bị (bạn tự làm, khoảng 30 phút)

1. Tạo repo **private** trên GitHub tên `lung-vfm-agents` (không thêm README).
2. Thư mục dự án đã có sẵn tại `E:\projects\lung-vfm-agents` (gồm CLAUDE.md, README.md, PROMPTS.md, docs/,
   reports/). Trong Ubuntu (WSL):
   ```bash
   echo 'export UV_PROJECT_ENVIRONMENT=$HOME/.venvs/lung-vfm-agents' >> ~/.bashrc && source ~/.bashrc
   mkdir -p ~/datasets
   cd /mnt/e/projects/lung-vfm-agents && git init -b main
   printf 'reports/\n' > .gitignore   # W1-1 sẽ bổ sung đầy đủ
   ```
3. Thư mục `reports/` chứa báo cáo Word và slide: không đưa lên GitHub (đã chặn trong .gitignore).
4. Commit đầu tiên và nối GitHub:
   ```bash
   git add . && git commit -m "docs: add design, CLAUDE.md, prompts"
   gh repo create lung-vfm-agents --private --source=. --push   # hoặc git remote add + git push
   ```
5. Mở VS Code: `code .` (góc dưới trái phải là "WSL: Ubuntu-22.04"), mở Claude Code, kiểm tra:
   ```text
   Đọc CLAUDE.md và mục "Tóm tắt đề tài", 4.1, 4.2 trong docs/design.md (grep tìm mục).
   Tóm tắt bằng tiếng Việt tối đa 15 dòng: đề tài, 6 tác tử, các công cụ, các ràng buộc phần cứng.
   Chưa tạo file nào.
   ```

---

## TUẦN 1 — Nền móng

### W1-1. Khung dự án và kiểm tra GPU

```text
Tạo khung dự án theo Phụ lục B của docs/design.md (package src/lungvfm/).
1) pyproject.toml dùng uv, Python 3.11; PyTorch lấy từ index cu128 của pytorch.org (explicit index);
   thư viện: monai, SimpleITK, pydicom, nibabel, lungmask, numpy, scipy, pandas, pydantic, pyyaml,
   python-dotenv, langgraph, mcp, qdrant-client, rank-bm25, sentence-transformers, pypdf, fastapi, uvicorn,
   gradio, matplotlib, pytest, ruff. Nhóm tùy chọn "train": nnunetv2.
2) .gitignore theo quy tắc 6 trong CLAUDE.md; .env.example (GEMINI_API_KEY, DATA_DIR, STORAGE_DIR, DEVICE,
   DEMO_MODE, GRADIO_USER, GRADIO_PASSWORD).
3) src/lungvfm/config.py đọc .env + configs/default.yaml.
4) scripts/check_gpu.py: in tên GPU, VRAM, phiên bản CUDA của torch, chạy thử phép nhân ma trận trên GPU.
5) tests/test_smoke.py tối thiểu.
Lập kế hoạch trước, chưa sửa file.
```
**Bạn tự làm:** `uv sync`, `uv run python scripts/check_gpu.py`, `uv run pytest -q`.
**Xong khi:** check_gpu in đúng RTX 5060 và phép tính chạy trên GPU; test pass.

### W1-2. Đọc dữ liệu, ẩn danh, tiền xử lý

```text
Đọc mục 4.4.1 trong docs/design.md. Viết:
1) src/lungvfm/io/: đọc DICOM series, .mhd/.raw, NIfTI thành SimpleITK Image; hàm anonymize_dicom xóa các thẻ
   định danh cơ bản theo DICOM PS3.15 (tên, ID, ngày sinh, địa chỉ, bệnh viện, bác sĩ, accession, ngày giờ).
   Cờ anonymized chỉ true khi hàm đã chạy; NIfTI/MHD đầu vào ghi "not_applicable".
2) src/lungvfm/preprocess/: resample spacing cấu hình được (mặc định 1 mm; linear cho ảnh, nearest cho mask);
   LƯU ẢNH HU GỐC (không clip); hàm window_hu riêng để từng mô hình tự gọi; tách phổi + 5 thùy bằng lungmask;
   không tách được thùy thì ghi "unknown", không đoán.
3) Hàm world_to_voxel / voxel_to_world tính đúng với origin, spacing, direction.
4) CLI: python -m lungvfm.preprocess.run --input ... --output ... --limit N; bỏ qua ca đã xử lý; log ca lỗi.
5) schemas.py: PreprocessResult (Pydantic).
Test bằng ảnh giả tạo bằng numpy (kể cả direction khác đơn vị). Lập kế hoạch trước.
```
**Xong khi:** test pass; chạy được trên 2–3 ca thật ở W1-3 và mở bằng 3D Slicer thấy mask phổi đúng.

### W1-3. Script tải dữ liệu

```text
Viết data/README.md và các script (KHÔNG tự chạy, đưa tôi lệnh chạy trong tmux):
1) data/download_luna16.sh: subset0.zip, annotations.csv, candidates_V2.csv từ nguồn chính thức (Zenodo theo
   trang luna16.grand-challenge.org) vào $DATA_DIR/luna16; wget -c; kiểm tra dung lượng trống; giải nén xong
   xóa zip; đếm số file .mhd.
2) data/lidc_subset.md: hướng dẫn tải ~130 ca LIDC-IDRI NGOÀI LUNA16 bằng tcia_utils (không cần NBIA Data Retriever) + script lọc
   (so SeriesInstanceUID, loại theo bệnh nhân) và chọn ca có nốt ≥ 3 mm bằng pylidc.
3) data/download_ct_rate.py: chọn ~200 ca validation CT-RATE (Hugging Face, token đã login sẵn) đủ dương/âm cho
   nhãn nốt phổi và xơ phổi; ở W1-3 chỉ chạy --dry-run để lưu danh sách vào configs/splits/ct_rate_val.json
   (KHÔNG tải ảnh; ~42 GB sẽ tải theo lô ở W2-2).
4) data/download_osic.sh: dùng Kaggle API tải OSIC Pulmonary Fibrosis Progression.
5) scripts/qc_overlay.py: xuất PNG 3 lát cắt mỗi ca, phủ mask thùy và vòng tròn tại nốt trong annotations.
Lập kế hoạch trước.
```
**Bạn tự làm:** đăng ký Hugging Face (đồng ý điều khoản CT-RATE, tạo token), Kaggle (token ở `~/.kaggle/access_token`, đồng ý
luật cuộc thi OSIC); chạy các script trong `tmux`; xem ảnh QC.
**Xong khi:** có LUNA16 subset0 (~89 ca, chỉ để kiểm tra pipeline), các ca LIDC ngoài LUNA16 (số thật ghi trong
`configs/splits/lidc_tn1.json`, có thể < 130), danh sách ~200 ca CT-RATE validation (`ct_rate_val.json`, chưa tải ảnh),
OSIC (CSV + 30 bệnh nhân ứng viên); ảnh QC đúng vị trí nốt.

### W1-4. RetinaNet baseline

```text
Tích hợp MONAI bundle lung_nodule_ct_detection (RetinaNet 3D, đã train trên LUNA16):
1) src/lungvfm/models/retinanet.py: tải bundle vào models/, tiền xử lý đúng như inference config của bundle,
   AMP, batch 1, vừa 8 GB; trả hộp 3D (tọa độ mm), điểm, model.name/version, VRAM tối đa, thời gian.
2) Không có trọng số → status "model_unavailable".
3) eval/nodule_froc.py: FROC + CPM theo giao thức LUNA16, chỉ để KIỂM TRA PIPELINE trên subset0 (ghi rõ trong
   kết quả: bundle đã thấy dữ liệu này, không phải kết quả đánh giá độc lập).
Chạy thử 2 ca, in danh sách hộp và VRAM. Lập kế hoạch trước.
```
**Xong khi:** trên 2 ca thử, nốt trong annotations được phát hiện; có bảng FROC kiểm tra pipeline.

### W1-5. RAG hướng dẫn lâm sàng

**Bạn tự làm:** tải PDF chính thức Lung-RADS v2026 (ACR, phát hành 11/2026; đã có ở `~/datasets/guidelines/Lung-RADS-v2026-Table-and-Notes.pdf`), Fleischner 2017 (Radiology), hướng dẫn IPF 2022
(AJRCCM) vào `$DATA_DIR/guidelines/`.

```text
Đọc mục 4.5. Viết src/lungvfm/rag/:
1) ingest.py: đọc PDF (pypdf), chia đoạn theo mục/bảng 300–600 token, overlap 10–15%, metadata = tài liệu,
   phiên bản, tiêu đề mục, SỐ TRANG THẬT.
2) Retriever: BM25 + bge-m3 (Qdrant local), gộp RRF k=60, rerank bge-reranker-v2-m3 (tắt được bằng config).
   Không tải được mô hình nhúng thì báo lỗi rõ ràng, không âm thầm đổi sang phương án khác.
3) search_guidelines(query) trả top 3–5 đoạn + trích dẫn [Tài liệu, Mục, Trang N].
4) eval/rag_eval.py: tỉ lệ trích dẫn đúng (top-1 và top-3, đúng cả tài liệu, mục, trang), recall@3, MRR trên
   eval/rag_queries.jsonl (~30 câu hỏi phủ 3 tài liệu; soạn câu nháp, để trống đáp án cho tôi điền), so 4 cấu hình
   vector / BM25 / RRF / RRF+rerank.
Lập kế hoạch trước.
```
**Bạn tự làm:** duyệt ~30 câu trong `eval/rag_queries.jsonl`, tự tra PDF và ghi đáp án (tài liệu, mục, trang) cho từng câu.
**Xong khi:** có tỉ lệ trích dẫn đúng trên ~30 câu và bảng 4 cấu hình.

---

## TUẦN 2 — VFM cho nốt phổi và sàng lọc

### W2-1. MedSAM2 và TN1

```text
Đọc mục 4.4.2 và giao thức TN1 ở mục 5.7.
1) Cài MedSAM2 theo README chính thức (repo bowang-lab/MedSAM2), ghi phiên bản/commit và giấy phép vào README.
   Nếu xung đột thư viện với môi trường chính, tạo môi trường riêng và gọi qua subprocess hoặc MCP (giải thích
   lựa chọn).
2) src/lungvfm/models/medsam2.py: nhận ảnh + hộp 3D từ RetinaNet → lấy lát giữa + hộp 2D → MedSAM2 lan truyền
   ra mask 3D; tính đường kính trục dài, đường kính trung bình, thể tích, HU trung bình, thùy (giao mask thùy).
3) Split: loại mọi bệnh nhân thuộc LUNA16 (888 ca), chia ~30 validation / ~100 test theo bệnh nhân, lưu
   configs/splits/lidc_tn1.json.
4) eval/tn1_nodule.py: chuẩn = đường viền đồng thuận ≥ 3/4 bác sĩ (pylidc); ghép hộp với nốt chuẩn theo khoảng
   cách tâm; Dice và sai số đường kính (mm) cho hộp RetinaNet, baseline ngưỡng HU + vùng liên thông trong hộp,
   và mask MedSAM2; độ đồng thuận giữa 4 bác sĩ làm trần. Xuất eval/results/tn1.md và .csv.
   Đo và làm tròn theo Lung-RADS v2026: đọc Note 2 (đo kích thước, trang 3 của PDF) và Note 3 (tăng trưởng và
   ngưỡng kích thước) trong `~/datasets/guidelines/Lung-RADS-v2026-Table-and-Notes.pdf` TRƯỚC khi viết code đo.
   Không dùng "làm tròn 1 chữ số" và không đoán ngưỡng nào: mọi ngưỡng và quy tắc làm tròn trích từ PDF kèm số
   trang; chưa sửa code đo cho tới bước này. Kích thước đưa vào báo cáo theo quy ước của PDF; số đo nội bộ
   dùng cho sai số TN1 (mm): hướng đề xuất là giữ diameter_mm số thực trong schema, chỉ làm tròn mm nguyên theo
   Note 2 khi Writer viết báo cáo; Critic so số đã làm tròn với giá trị công cụ làm tròn cùng cách (một hàm
   dùng chung). Lập kế hoạch rồi hỏi tôi trước khi đổi schema hoặc Critic.
5) Thêm nodule_type vào schemas.py (mặc định not_assessed); nhãn chuẩn từ texture LIDC.
6) Kiểm Supplementary Table 1 của MedSAM2 (arXiv 2504.03600) xem có huấn luyện trên LIDC không.
Chạy thử 2 ca trước, in thời gian và VRAM. Lập kế hoạch trước.
```
**Xong khi:** có Bảng TN1; vài ca có ảnh lớp phủ mask MedSAM2 + hộp RetinaNet để kiểm tra bằng mắt.

### W2-2. CT-CLIP và TN2

```text
Đọc giao thức TN2 ở mục 5.7.
1) Cài CT-CLIP theo README chính thức (repo của nhóm tác giả CT-RATE), tải trọng số đúng phiên bản, ghi giấy phép.
   Đo VRAM; nếu không vừa 8 GB thì để code chạy được trên cloud qua biến DEVICE/đường dẫn trong .env.
2) src/lungvfm/models/ct_clip.py: tiền xử lý đúng như tác giả; screen(image, prompts) trả xác suất cho từng
   bất thường; prompt đọc từ configs/clip_prompts.yaml (3–5 cặp dương/âm mỗi bất thường, lấy trung bình).
3) Tải ảnh CT-RATE theo lô 20 ca bằng data/download_ct_rate.py (--batch-size 20 --batch K --no-keep --run-cmd ...):
   tải lô → chạy CT-CLIP → lưu kết quả (xác suất từng ca) → xóa ảnh, vì cả tập ~42 GB. Lưu kết quả từng lô để chạy tiếp được.
4) eval/tn2_screening.py trên ~200 ca CT-RATE validation: AUC; chọn ngưỡng trên một nửa, báo độ nhạy/độ đặc hiệu
   trên nửa còn lại. Xuất eval/results/tn2.md.
Lập kế hoạch trước.
```
**Xong khi:** có Bảng TN2 cho nốt phổi và xơ phổi (chạy trên PC hoặc cloud).

---

## TUẦN 3 — Xơ phổi

### W3-1. Công cụ hỗ trợ gán nhãn

```text
1) data/osic_select.py: chuyển DICOM OSIC sang NIfTI đã resample, chọn 20 ca lát mỏng nhất, phủ đủ phổi, LOẠI ca
   hu_suspect=true trong meta.json của bước tiền xử lý (ghi số ca bị loại);
   lưu configs/splits/osic_selected.json.
2) scripts/make_draft_fibrosis.py: VFM gán nhãn trước CHỈ cho 10 ca huấn luyện (ngưỡng HU ở đáy phổi/dưới màng
   phổi làm hộp cho MedSAM2) để tôi chỉnh trong 3D Slicer; 2 lớp: 0 không xơ, 1 xơ. Script từ chối ca test.
   10 ca test tôi gán từ đầu; ghi lại chỉ số các lát đã gán.
3) docs/labeling_guide.md: mở ca trong 3D Slicer, sửa bằng Segment Editor trên 10–15 lát cách đều, tiêu chí
   nhận diện tổ ong/lưới/kính mờ bằng lời, cách lưu, ghi tiến độ vào labels_progress.csv.
4) configs/splits/osic_tn3.json: 10 ca huấn luyện, 10 ca test, theo bệnh nhân, seed cố định; tạo file này
   TRƯỚC khi chạy make_draft_fibrosis.py.
Lập kế hoạch trước.
```
**Bạn tự làm:** chỉnh nhãn 10 ca huấn luyện (khoảng 20–40 phút/ca) và gán từ đầu 10 ca test (lâu hơn). Đây là phần tốn thời gian nhất, làm song song với W2.
**Xong khi:** có 10 ca huấn luyện đã chỉnh tay và 10 ca test gán từ đầu.

### W3-2. Ba phương án xơ phổi và TN3

```text
Đọc mục 4.4.3 và giao thức TN3.
1) Phương án A (zero-shot): vùng nghi ngờ → hộp prompt cho MedSAM2 → hợp nhất mask → % xơ toàn phổi và theo thùy.
2) Phương án B (few-shot): chọn MỘT bộ trích đặc trưng 3D công khai chạy được ≤ 8 GB (CT-FM, VoxelFM hoặc
   GreenRFM – kiểm tra mã, trọng số, giấy phép, VRAM rồi đề xuất cho tôi chọn); đóng băng, huấn luyện decoder nhỏ.
3) Baseline nnU-Net v2 (uv sync --extra train): chuẩn bị dataset, chỉ k = 10, 3 seed, 100 epoch;
   viết scripts/train_nnunet_tn3.sh (tôi tự chạy trong tmux).
4) eval/tn3_fibrosis.py: đầu dò k = 5, 10 và nnU-Net k = 10, lặp 3 seed; Dice và sai số % xơ trên tập test (mean ± std); vẽ đường cong
   theo k. Xuất eval/results/tn3.md.
Chạy thử với 1 seed, k = 5 trước. Lập kế hoạch trước.
```
**Xong khi:** có Bảng TN3 và đường cong hiệu quả nhãn.

---

## TUẦN 4 — Hệ đa tác tử và giao diện

### W4-1. Schema, MCP server, Verifier

```text
Đọc mục 4.2.3 (Verifier), 4.4 (công cụ, định dạng đầu ra) và Bảng 4.2.
1) Hoàn thiện schemas.py cho mọi công cụ (status ok | model_unavailable | error; model.name/version; vram; time).
2) src/lungvfm/mcp_server/: đóng gói 9 công cụ ở Bảng 4.3; mô tả công cụ rõ ràng (làm gì, đơn vị, khi nào dùng).
3) src/lungvfm/verify/: compare_findings theo Bảng 4.2; ngưỡng đọc từ configs/default.yaml; script chọn ngưỡng
   trên tập validation và ghi lại giá trị đã chọn.
4) Test cho từng quy tắc Verifier với dữ liệu giả.
Lập kế hoạch trước.
```

### W4-2. Đồ thị đa tác tử với Gemini

**Bạn tự làm:** tạo API key tại Google AI Studio, ghi `GEMINI_API_KEY` vào `.env`.

```text
Đọc mục 4.2, 4.3 (CaseState, Hình 4.3) và 5.6.
1) src/lungvfm/agents/llm.py: gọi Gemini, timeout, retry, log token/thời gian vào agent_traces; hỗ trợ FakeLLM
   cho test.
2) graph.py: supervisor → vision_orchestrator → verifier → guideline → writer ⇄ critic (tối đa 2 vòng) →
   human_review (interrupt của LangGraph); nhánh task="qa" trả lời từ kết quả đã lưu.
3) Tác tử gọi công cụ qua MCP. Vision Orchestrator: LLM chỉ chọn nhánh; prompt hộp và tham số do code tạo.
4) Writer chỉ dùng placeholder cho số; Critic lớp 1 bằng code (±0.1), lớp 2 bằng LLM theo tiêu chí.
5) run_config: models = vfm | baseline | both; agents = single (A1) | multi (AM) | multi_no_verifier |
   multi_no_critic.
6) Prompt ở agents/prompts/*.md. Test đầu–cuối với FakeLLM + công cụ giả.
Lập kế hoạch trước.
```
**Xong khi:** một ca thật chạy đầu–cuối, dừng ở bước duyệt; Critic bắt được lỗi khi cố tình sửa sai một số.

### W4-3. API, Gradio và chế độ demo

```text
Đọc mục 4.6, 4.7, 4.8.
1) SQLite (SQLAlchemy) theo Bảng 4.4; FastAPI theo Bảng 4.5.
2) Gradio: tải ca + chọn run_config; xem lát cắt có lớp phủ (mask nốt, hộp RetinaNet, mask xơ bán trong suốt),
   bảng phát hiện có độ chắc chắn và cờ; báo cáo nháp, sửa, duyệt; khung hỏi đáp.
3) DEMO_MODE=1: đọc kết quả tính sẵn từ demo_cases/, không gọi mô hình vision; tác tử và hỏi đáp vẫn chạy.
4) Gradio bật auth từ GRADIO_USER/GRADIO_PASSWORD khi chạy với server_name 0.0.0.0.
Lập kế hoạch trước.
```
**Xong khi:** demo trọn UC-01 trên trình duyệt với một ca thật; chế độ demo chạy được không cần GPU.

---

## TUẦN 5 — Cloud và thực nghiệm

### W5-2. Docker và chạy trên RunPod

```text
1) Dockerfile (image CUDA 12.8 + PyTorch, cài bằng uv); KHÔNG copy .env, dữ liệu, trọng số vào image.
2) docker-compose.yml: app (FastAPI + Gradio) + qdrant; mount /workspace/data, /workspace/models từ volume bền.
3) docs/deploy_runpod.md: tạo Pod mẫu PyTorch 2.8/CUDA 12.8 (RTX A5000 hoặc A40), gắn volume, tải mô hình và
   dữ liệu demo, mở cổng 7860/8000, bật auth, chạy thí nghiệm hàng loạt trong tmux, và TẮT Pod khi xong.
Lập kế hoạch trước.
```
**Bạn tự làm:** nạp tiền RunPod (khoảng 10 USD), bật MFA, tạo Pod theo hướng dẫn, chạy TN2 nếu cần GPU lớn.

### W5-3. TN5 (cấy lỗi, hiệu năng) và phân tích lỗi

**Bạn tự làm:** chuẩn bị 20–30 ca đầu–cuối (LIDC ngoài LUNA16, CT-RATE validation), lưu `eval/e2e_cases.jsonl`.

```text
Đọc giao thức TN5 ở mục 5.7.
1) eval/inject.py: cấy lỗi bằng code với seed cố định (số sai, tráo số giữa nốt, sai đơn vị, bỏ sót nốt, thiếu mục).
2) eval/tn5_agents.py: chạy A1, AM, AM−V, AM−C trên lần sạch và từng loại lỗi (A1 cũng dùng placeholder);
   tỉ lệ bắt lỗi theo loại, tỉ lệ báo nhầm; thời gian, VRAM tối đa, token từ agent_traces (trung vị, IQR).
3) eval/error_analysis.py: gom ca sai theo 5 nhóm: (1) VFM sai do prompt, (2) VFM sai do khác miền dữ liệu,
   (3) baseline sai, (4) Verifier gắn cờ nhầm hoặc bỏ lọt, (5) lỗi RAG/Writer/Critic; mỗi nhóm số ca và 2 ví dụ.
4) eval/run_all.py chạy lại TN1, TN2, TN3, TN5 và xuất toàn bộ bảng.
Lập kế hoạch trước.
```
**Xong khi:** có đủ bảng kết quả TN1, TN2, TN3, TN5 và phân tích lỗi.

---

## TUẦN 6 — Hoàn thiện

### W6-1. Gói demo cho laptop

```text
1) scripts/export_demo.sh: chạy 5 ca demo, lưu kết quả vào demo_cases/, đóng gói demo_cases + trọng số tự
   huấn luyện + chỉ mục RAG thành một file zip (không gồm .env).
2) docs/run_on_laptop.md: cài trên laptop (WSL, uv sync, .env, giải nén gói demo, DEMO_MODE=1, chạy UI) và cách
   mở giao diện trên cloud từ laptop.
```
**Bạn tự làm:** thử trên laptop RTX 3050; quay video demo 2–5 phút làm dự phòng.

### W6-2. Hình và bảng cho báo cáo

```text
Từ eval/results/, xuất hình chất lượng cao cho báo cáo: đường cong FROC, đường cong hiệu quả nhãn TN3,
3 ví dụ lớp phủ nốt (MedSAM2 + hộp), 2 ví dụ mask xơ, ảnh chụp giao diện; đặt tên theo số hình trong báo cáo
(hinh_6_1.png …). Gom các bảng kết quả vào eval/results/summary.md theo thứ tự TN1, TN2, TN3, TN5.
```
**Bạn tự làm:** điền số liệu và hình vào Chương 6–7 của báo cáo Word; làm slide.

### W6-3. Kiểm tra cuối

```text
Kiểm tra toàn bộ repo: mọi test pass; ruff sạch; không có dữ liệu, trọng số, .env, đường dẫn cá nhân trong git;
README có cài đặt, cách chạy, kết quả chính, nguồn và giấy phép dữ liệu/mô hình; CLAUDE.md đánh dấu đủ tiến độ.
Liệt kê những gì còn thiếu so với docs/design.md.
```

---

## Tóm tắt lộ trình

| Tuần | Bước | Kết quả |
| --- | --- | --- |
| 1 | W1-1 → W1-5 | Môi trường, dữ liệu, tiền xử lý, RetinaNet, RAG |
| 2 | W2-1, W2-2 | MedSAM2 (TN1), CT-CLIP (TN2) |
| 3 | W3-1, W3-2 | Nhãn xơ phổi, TN3 |
| 4 | W4-1 → W4-3 | MCP, Verifier, đồ thị tác tử, API, Gradio, demo |
| 5 | W5-2, W5-3 | Docker/cloud, TN5 (cấy lỗi, hiệu năng), phân tích lỗi |
| 6 | W6-1 → W6-3 | Gói demo laptop, hình/bảng báo cáo, kiểm tra cuối |

Song song suốt 6 tuần: gán nhãn xơ phổi (tuần 2–3), viết Chương 2 khi đọc tài liệu, cập nhật Chương 3–5 khi
thiết kế thay đổi.
