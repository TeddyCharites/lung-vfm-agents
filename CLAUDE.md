# CLAUDE.md — lung-vfm-agents

Đề tài nghiên cứu khoa học sinh viên (cá nhân): **Nghiên cứu mô hình đa tác tử kết hợp Vision Foundation
Models trong phân tích hình ảnh CT phổi.** Repo này xây **từ đầu**; repo cũ `lung-ct-agents` chỉ để tham khảo,
không chép code từ đó trừ khi người dùng yêu cầu.

**Thiết kế:** `docs/design.md` là nguồn chính (yêu cầu, kiến trúc, tác tử, công cụ, schema, CSDL, API,
thí nghiệm, kế hoạch). Đừng đọc cả file mỗi lần: grep đúng mục ("4.2", "4.4.3", "5.7", "Phụ lục B") rồi đọc
mục đó trước khi code phần liên quan. CLAUDE.md và design.md mâu thuẫn thì hỏi người dùng. Thiết kế đổi thì
sửa `docs/design.md`.

**Tiến độ:** theo các bước trong `PROMPTS.md` (W1-1 … W6-3). Đánh dấu ở mục "Tiến độ" cuối file này.

## Ngữ cảnh người dùng

- Sinh viên Khoa học Máy tính, đang học. Giải thích ngắn **vì sao** chọn cách làm (1–3 câu), nhất là phần ảnh
  y tế, VFM và tác tử. Người dùng phải hiểu được code để bảo vệ.
- Trả lời bằng **tiếng Việt**. Code, tên biến, comment, commit message bằng **tiếng Anh**.
- Thời gian: **6 tuần**. Ưu tiên luồng đầu–cuối chạy được sớm, rồi mới tối ưu.

## Máy và môi trường

- Windows + **WSL2 Ubuntu**. Repo ở **`E:\projects\lung-vfm-agents`** (trong WSL: `/mnt/e/projects/lung-vfm-agents`).
- Đọc/ghi nhiều file nhỏ qua `/mnt/e` từ WSL chậm, nên:
  - **Môi trường Python** đặt trong WSL, không đặt trong repo: `export UV_PROJECT_ENVIRONMENT=$HOME/.venvs/lung-vfm-agents`
    (ghi vào `~/.bashrc`).
  - **Dữ liệu và kết quả trung gian** (LUNA16, LIDC, CT-RATE, OSIC, ảnh đã tiền xử lý, trọng số) ở `DATA_DIR=~/datasets`
    trong WSL (ổ ảo của WSL nằm trên ổ E:). Không đặt dữ liệu huấn luyện trong repo hay dưới `/mnt/*`.
  - Ổ C gần đầy: không ghi file nặng vào `/mnt/c`.
- PC: i5-12400F, RAM 32 GB, **RTX 5060 8 GB (Blackwell)**. PyTorch **bắt buộc bản CUDA 12.8 (`cu128`)**.
- Laptop trình diễn: RTX 3050 6 GB, RAM 16 GB (cùng bản `cu128` chạy được).
- GPU cloud: RunPod, mẫu PyTorch 2.8 / CUDA 12.8, RTX A5000 24 GB hoặc A40 48 GB. Chỉ dùng từ tuần 3–5 và
  hôm demo.
- Python 3.11, quản lý bằng **uv**. LLM: **Gemini API** (Google AI Studio), khóa trong `.env`.

### Giới hạn 8 GB VRAM

- Suy luận 3D: batch 1, `torch.autocast` (AMP), cửa sổ trượt theo config của từng mô hình; hết bộ nhớ thì giảm
  `roi_size` / `sw_batch_size`. Gọi `torch.cuda.empty_cache()` giữa các mô hình.
- Mỗi lần chạy mô hình ghi `torch.cuda.max_memory_allocated()` vào kết quả (phục vụ phần hiệu năng của TN5).
- CT-CLIP có thể không vừa 8 GB: hỗ trợ chạy trên cloud bằng cùng code (đọc `DEVICE`, đường dẫn từ
  `.env`).
- Không chạy LLM cục bộ cùng lúc với mô hình 3D.

### Tài liệu hướng dẫn lâm sàng

- PDF hướng dẫn (Lung-RADS v2026, Fleischner 2017, IPF 2022) nằm ở `~/datasets/guidelines/`, **ngoài repo**, có
  bản quyền (ACR, Radiology, ATS/ERS/JRS/ALAT): không commit, không phân phối lại, chỉ trích dẫn.
- Lung-RADS dùng bản **v2026** (ACR, phát hành 11/2026), không dùng v2022.

## Kiến trúc (tóm tắt)

```
ui (Gradio, DEMO_MODE) -> api (FastAPI) -> agents (LangGraph)
supervisor -> vision_orchestrator -> verifier -> guideline -> writer <-> critic -> human_review (interrupt)
công cụ (MCP): preprocess_ct | screen_ct_clip | detect_nodules | segment_nodule_medsam2 |
               segment_lobes (lungmask) | segment_fibrosis_vfm | segment_fibrosis_nnunet | compare_findings | search_guidelines
dữ liệu: SQLite (kết quả, báo cáo, trace) | thư mục storage (NIfTI, mask) | Qdrant local (vector)
```

Cấu trúc thư mục: theo Phụ lục B của `docs/design.md` (`src/lungvfm/...`).

## Quy tắc bắt buộc

1. **Không bịa số liệu.** Mọi con số trong báo cáo đến từ JSON của công cụ. Writer chỉ dùng placeholder
   (`{nodule_1.diameter_mm}`); Critic lớp 1 kiểm tra bằng code (±0.1). Báo cáo **không dùng dấu phân cách
   hàng nghìn** (viết `1436.8`, không viết `1.436,8`).
2. **Không trả kết quả giả.** Không có trọng số / mô hình lỗi → `status: "model_unavailable"` hoặc `"error"`,
   danh sách rỗng. Không tự tính "confidence". Không đoán thùy phổi (ghi `"unknown"`).
3. **Ghi đúng mô hình và phiên bản** trong mọi kết quả (`model.name`, `model.version`).
4. **Ẩn danh DICOM** khi nhận; cờ `anonymized` chỉ `true` khi hàm ẩn danh đã chạy. Không log thông tin bệnh nhân.
5. **Chống rò rỉ dữ liệu khi đánh giá:** không đánh giá RetinaNet trên LUNA16; CT-CLIP chỉ dùng tập validation
   CT-RATE; ca huấn luyện few-shot/nnU-Net không nằm trong test. Chia theo bệnh nhân, lưu split ở `configs/splits/`.
6. **Không commit**: dữ liệu (`*.nii.gz`, `*.dcm`, `*.mhd`, `*.raw`, `*.zip`), trọng số (`*.pt`, `*.pth`,
   `*.ckpt`, `*.safetensors`), `.env`, khóa API, `data/storage/`, `*.db`, `qdrant_local/`, `demo_cases/`.
7. Đầu ra công cụ theo **schema Pydantic** trong `src/lungvfm/schemas.py`. Đổi schema thì cập nhật test.
8. Prompt tác tử ở `src/lungvfm/agents/prompts/*.md` (có phiên bản). Prompt CT-CLIP ở `configs/clip_prompts.yaml`.
9. Báo cáo sinh ra luôn có dòng: "Báo cáo do AI soạn nháp – cần bác sĩ duyệt", và liệt kê cờ không chắc chắn.
10. Tôn trọng giấy phép: VISTA3D code Apache 2.0, trọng số NVIDIA non-commercial (chỉ nghiên cứu); CT-RATE CC BY-NC-SA
    4.0, không phân phối lại, phải trích dẫn. Ghi nguồn dữ liệu và mô hình trong README.

## Cách làm việc

- Trước khi sửa nhiều file: **lập kế hoạch ngắn**, chờ người dùng đồng ý.
- Mỗi tính năng: code → test (pytest, dữ liệu giả bằng numpy, LLM/công cụ giả lập) → chạy test → báo kết quả.
  Không báo "xong" khi chưa chạy.
- Code mô hình: chạy thử **2–3 ca** trước, in thời gian và VRAM, rồi mới chạy cả tập.
- Lệnh chạy lâu (tải dữ liệu, huấn luyện, chạy hàng loạt): viết script và **đưa người dùng lệnh chạy trong tmux**,
  không tự chạy trong phiên chat.
- Mỗi thí nghiệm xuất bảng kết quả ra `eval/results/<TN>.md` và `.csv`, ghi số ca, seed, phiên bản mô hình.
- Commit nhỏ: `feat: …`, `fix: …`, `test: …`, `docs: …`.

## Workflow với subagent và lệnh tắt

Đã cấu hình trong `.claude/` (commit cùng repo):

- **Subagent:** `reviewer` (soát luật CLAUDE.md trước khi commit), `test-runner` (chạy test/lint, sửa lỗi nhỏ),
  `eval-auditor` (soát rò rỉ dữ liệu và chỉ số trước khi báo số liệu), `doc-writer` (chuyển kết quả thành văn bản báo cáo).
- **Lệnh tắt:** `/next-step` (mở bước tiếp theo ở chế độ lập kế hoạch), `/check` (test + lint + reviewer),
  `/done W1-1` (kiểm tiêu chí "Xong khi", đánh dấu tiến độ, đề xuất commit), `/tn-report TN1` (soát + viết kết quả).
- Vòng làm việc chuẩn mỗi bước: `/next-step` → duyệt kế hoạch → code + test → `/check` → `/done <mã bước>`.
- Sau mỗi thí nghiệm: `/tn-report <TN>` trước khi đưa số liệu vào báo cáo.
- Không bao giờ `git push` hay xóa dữ liệu khi chưa được người dùng cho phép.

## Lệnh thường dùng

```bash
uv sync                                   # cài thư viện
uv run python scripts/check_gpu.py        # kiểm tra GPU
uv run pytest -q                          # test
uv run ruff check . --fix                 # lint
uv run python -m lungvfm.ui.app           # giao diện (chế độ demo: chưa có, làm ở W4-3)
uv run uvicorn lungvfm.api.main:app --reload
```
(Cập nhật khi lệnh thực tế thay đổi.)

## Tiến độ

- [x] W1-1 Khung dự án, môi trường, kiểm tra GPU
- [x] W1-D Demo khung end-to-end (dữ liệu tổng hợp, tool stub)
- [x] W1-2 Đọc dữ liệu, ẩn danh, tiền xử lý
- [x] W1-3 Script tải dữ liệu
- [x] W1-4 RetinaNet baseline
- [x] W1-5 RAG hướng dẫn lâm sàng
- [x] W2-1 MedSAM2 + TN1
- [x] W2-2 CT-CLIP + TN2
- [ ] W3-1 Gán nhãn xơ phổi (công cụ hỗ trợ)
- [ ] W3-2 Xơ phổi: zero-shot, few-shot, nnU-Net + TN3
- [x] W4-1 Schema, MCP server, Verifier
- [ ] W4-2 Đồ thị đa tác tử + Gemini
- [ ] W4-3 API + Gradio + chế độ demo
- [ ] W5-2 Docker + cloud
- [ ] W5-3 TN5 (cấy lỗi, hiệu năng), phân tích lỗi
- [ ] W6-1 Gói demo cho laptop
- [ ] W6-2 Hình, bảng cho báo cáo
- [ ] W6-3 Kiểm tra cuối

## Ghi chú quyết định

- (ghi ngày + quyết định quan trọng, ví dụ chọn bộ trích đặc trưng nào, ngưỡng Verifier đã chọn)
- 2026-12-16 (W1-1): `torch 2.8.0+cu128`, `torchvision 0.23.0+cu128` (khóa trong `uv.lock`). `STORAGE_DIR` mặc định `~/lung-vfm-storage`. `DATA_DIR`/`STORAGE_DIR` phải là đường dẫn tuyệt đối; dưới `/mnt/` bị từ chối trừ khi `ALLOW_MNT_PATHS=1`.
- 2026-12-16 (W1-D): duyệt báo cáo bị từ chối nếu thiếu dòng bắt buộc; thiếu cờ chỉ cảnh báo và ghi vào `report.json`.
- 2026-12-16 (sau review W1-D): `mask_box_disagree` dùng IoU 3D giữa bbox mask và hộp detector (`min_box_iou` 0.5, chưa chọn trên validation); đường kính đo trên lát axial có diện tích mask lớn nhất, trên bao lồi; hộp không có mask → cờ cấp ca `box_without_mask`.
- 2026-12-16 (sau review W1-D): kiểm mục, dòng, cờ, đúng nốt, đúng đơn vị và câu khẳng định chẩn đoán nằm trong node critic (code). Duyệt bị từ chối nếu thiếu dòng hoặc mục bắt buộc; câu khẳng định chẩn đoán do AI soạn còn nguyên văn trong bản cuối thì từ chối duyệt, câu bác sĩ tự viết chỉ ghi cảnh báo. Mẫu ở `configs/critic_rules.yaml`.
- 2026-12-17 (W1-2): ảnh chuẩn giữ spacing gốc (LPS, HU); mọi định dạng kẹp giá trị < -1024 HU về -1024 và ghi `clamped_voxels` (OSIC -2048/-3024, LUNA16 -2000). Lát không đều: lệch ≤1% đọc thường, khe ≤2× trung vị thì dựng lại lưới z (`slice_irregular`), lớn hơn thì từ chối. `case_id` = HMAC với `CASE_ID_SALT`.
- 2026-12-17 (W1-2): OSIC có ca lệch HU ~-1000 trong chính file DICOM (intercept 0). Thêm `hu_suspect` (HU trung vị phổi ngoài [-950,-600] hoặc >20% voxel trong elip nội tiếp bị kẹp). Ca `hu_suspect=true` bị loại khỏi mọi thí nghiệm; báo cáo ghi số ca bị loại và lý do. Không tự hiệu chỉnh HU.
- 2026-12-17: chuyển Lung-RADS từ v2022 sang **v2026** (tệp `Lung-RADS-v2026-Table-and-Notes.pdf`). Đã đối chiếu trong PDF: Note 2 (trang 3) đo trục dài/ngắn làm tròn mm nguyên, đường kính trung bình cũng làm tròn mm nguyên; Note 3: tăng trưởng = tăng ≥ 2 mm đường kính trung bình trong 12 tháng. Mọi ngưỡng khác phải trích từ PDF, không đoán.
- Việc để lại cho W2-1 (hướng đề xuất, chưa code): giữ `diameter_mm` là số thực trong schema (dùng cho sai số TN1); chỉ làm tròn mm nguyên theo Note 2 của Lung-RADS v2026 khi Writer viết báo cáo; Critic so số đã làm tròn trong báo cáo với giá trị công cụ làm tròn đúng cùng cách (một hàm làm tròn dùng chung cho Writer và Critic). Cần đối chiếu với dung sai ±0.1 của quy tắc 1 khi code; chưa sửa code đo.
- 2026-12-17 (W1-2): thùy = LTRCLobes thô (không hậu xử lý, không fusion) → cắt theo mask R231 → khối lớn nhất mỗi thùy → điền gần nhất (`lobe_fill="nearest"`); fusion lungmask mất >8 phút/ca xơ, hậu xử lý lungmask từng giữ nhầm "RLL" ở đệm bàn chụp. Cờ `lobe_lung_mismatch` (>5% nhãn thùy ngoài mask R231) = nghi ngờ mask thùy (đã gặp: nhãn RLL nằm trên đệm bàn chụp, R231 đúng): không loại khỏi TN3, chỉ loại khỏi phân tích cần thùy. Đọc series: khe lớn nhất ≤ 2×(1+1%) trung vị thì dựng lại lưới z; đúng 1 lát lạc ở đầu/cuối (khe > 5×) thì bỏ (`dropped_outlier_slice`); vị trí z trùng thì từ chối.
- Việc để lại cho W4-1: đổi tên công cụ `segment_lobes_vfm` → `segment_lobes` (thùy lấy từ lungmask, không phải VFM) khi làm schema và MCP server.
- 2026-12-17 (W1-3 xong): LUNA16 subset0 89 ca, LIDC 95 ca (30/65), danh sách CT-RATE 200 ca, OSIC 30 ca. Ảnh QC: đã xem 1 nốt 13.6 mm, đúng vị trí; nốt nhỏ kiểm định lượng ở W1-4 (FROC so với annotations.csv). Review: sửa lỗi `case_id` trùng cho file `.mhd`/`.nii` có dấu chấm trong tên.
- 2026-12-17 (sau review W1-2): log và `errors.jsonl` chỉ in nội dung `SafeError` (`lungvfm/safelog.py`), lỗi khác chỉ in loại và vị trí; CLI đụng dữ liệu bệnh nhân gọi `setup_safe_logging()`. Mask phổi < 500 mL → `lung_status=error`; thùy rỗng → `lobes_status=unknown`. Kết quả 30 ca OSIC không đổi.
- Việc để lại cho W1-4 (từ review): ca có lỗi phổi/thùy không được chạy lại (`is_finished` chỉ xét `status`); `discover_cases` chỉ xét file đầu khi nhận thư mục DICOM; script tải và đánh giá mới phải dùng `setup_safe_logging()` nếu đụng dữ liệu bệnh nhân.
- Việc để lại (từ review, chưa gắn bước): `download_lidc.py` coi series tải dở là xong; danh sách ẩn danh thiếu vài thẻ (PatientWeight, EthnicGroup, VR PN); `qc_overlay.py` chưa nhận `lobe_mask.nii.gz` của bước tiền xử lý; CSV trong `eval/results/` chưa ghi phiên bản mô hình.
- 2026-12-17 (W1-2 xong): 30 ca OSIC → 29 xử lý, 1 lỗi (vị trí z trùng), 2 `hu_suspect`, 27 ca sạch cho TN3, 5 `lobe_lung_mismatch` (22 ca cho phân tích cần thùy), 0 timeout; đã xem mask trong 3D Slicer. Cache tải lên của Gradio tự xóa sau 10 phút và khi tắt app (`delete_cache`).
- 2026-12-16 (W1-D): demo đầu–cuối dùng tool stub (`status="stub"`, độ chắc chắn `not_assessed`, `LLM_MODE=fake`); thay mô hình thật bằng cách đổi hàm trong `TOOL_REGISTRY`.
- 2026-12-16 (sau W1-D): đã sửa 3 lỗi còn mở sau review (kiểm số, dấu phân cách hàng nghìn, stub ca có xơ). Critic coi mọi cụm chữ số là số đo, trừ mã ca, `nodule_N`, `mm3`, `2D/3D` và tên mô hình.
- Việc để lại cho W4-3: từ chối duyệt chỉ nằm ở `CaseRunner.review`; API phải đi qua hàm này.
- Việc để lại cho W5-2: trước khi đưa ca thật lên cloud, thu hẹp `allowed_paths` về `STORAGE_DIR/demo`.
- 2026-12-16 (đổi phương pháp): khớp mask–hộp chỉ là kiểm nhất quán; nguồn độc lập là CT-CLIP và luật HU/hình thái; RQ4 đo precision theo mức tin cậy trên LIDC. TN5 là thí nghiệm cấy lỗi (A1 cũng dùng placeholder), gồm cả đo hiệu năng (TN6 cũ).
- 2026-12-16 (đổi phương pháp): TN1 bắt buộc loại LUNA16 (95 ca đạt tiêu chí, 30 validation / 65 test, thay cho dự kiến ~130 = 30/100; chốt ở W2-1), thêm baseline ngưỡng HU và trần đồng thuận 4 bác sĩ. TN3 còn 20 ca (10/10), nnU-Net chỉ k=10, 3 seed, 100 epoch. Bỏ TN4/VISTA3D (hướng phát triển); thùy lấy từ lungmask. Tên công cụ `segment_lobes_vfm` giữ nguyên tới W4-1.
- Việc để lại cho W2-1: hỏi tác giả MedSAM2 có huấn luyện trên LIDC không (đối chiếu Supplementary Table 1, arXiv 2504.03600); thêm `nodule_type` vào schema.
- 2026-12-16 (TN3): chia train/test trước khi gán nhãn; chỉ 10 ca huấn luyện được VFM gán nhãn trước, 10 ca test gán từ đầu; chỉ số test tính trên các lát đã gán tay.
- 2026-12-16 (W1-5): đánh giá RAG bằng ~30 câu hỏi có đáp án người dùng tự tra; chỉ số chính là tỉ lệ trích dẫn đúng (tài liệu, mục, trang).
- Hạn chế (TN1): chưa loại trừ chồng lấn dữ liệu huấn luyện giữa MedSAM2 và LIDC-IDRI.
- 2026-12-16 (W3-2): nnU-Net (ignore label) và đầu dò few-shot đều chỉ học trên các lát đã chỉnh tay, bỏ qua lát còn mask nháp, để so sánh RQ2 công bằng.
- Hạn chế (duyệt báo cáo): câu chẩn đoán do AI soạn chỉ cần sửa 1 từ là duyệt được, chỉ còn cảnh báo trong `report.json`.
- 2026-12-17 (W1-4): RetinaNet bundle 0.6.11, trọng số ở `$DATA_DIR/models/`. MONAI 1.6 đặt tâm anchor lệch nửa stride so với lúc huấn luyện → dùng `CornerAnchorGenerator`; đổi phiên bản MONAI thì chạy lại `eval/nodule_froc.py --check 2`. GPU 8 GB: patch 384×384×160. Ca tổng hợp nhận biết bằng cờ trong header NIfTI (không đoán từ voxel); chỉ ca có cờ mới dùng stub. `detector.score_threshold` 0.5 chưa tinh chỉnh.
- 2026-12-22 (W1-5, code xong, chưa tick): RAG lai BM25 + bge-m3 (Qdrant local) + RRF k=60 + rerank bge-reranker-v2-m3, mô hình ghim commit, nạp offline từ `$DATA_DIR/models/rag/`; chỉ mục ở `$STORAGE_DIR/rag/index`. Trích dẫn dùng số trang PDF (đếm từ 1), số trang in ở `printed_page`. Trích dẫn qua placeholder `{guideline_N.citation}`; Critic chỉ miễn kiểm chẩn đoán cho trích dẫn có trong kết quả RAG, và có thêm `forbidden_claims` cho "Kết luận: ung thư…", "phù hợp với ung thư…", "Nốt N là ác tính" (runtime 2026-12-20). Chưa có ngưỡng "không tìm thấy" (điểm top-1 mọi câu lưu trong CSV để chọn sau). Câu hỏi eval tự diễn đạt, không chép PDF; kết quả chỉ ghi id/tài liệu/mục/trang/điểm.
- 2026-12-27 (W1-5 xong): 30 câu có đáp án, `gold_source=ai_cross_checked` — đáp án do AI soạn từ PDF và được một lượt AI độc lập thứ hai đối chiếu với PDF (30/30); **sinh viên chưa tự kiểm tra**, ghi rõ điều này khi báo cáo số. rrf_rerank: top-1 0.50 (15/30), top-3 0.67, recall@3 (tài liệu+trang) 0.93, MRR 0.584; vector top-1 0.43, bm25 0.33, rrf 0.47. Chênh giữa đúng trang và đúng cả mục chủ yếu do cách đặt tên mục. Chưa chọn ngưỡng "không tìm thấy" (điểm rerank top-1: trong phạm vi thấp nhất 0.109, ngoài phạm vi cao nhất 0.085).
- 2026-12-27 (W1-4 xong): FROC trên 89 ca LUNA16 subset0, 112 nốt: CPM 0.913 — **chỉ kiểm tra pipeline**, bundle đã huấn luyện trên LUNA16, không được báo cáo như hiệu năng phát hiện. Patch 384×384×160, VRAM tối đa 4970 MB, 32.4 s/ca (máy chạy song song eval RAG ở một phần thời gian). eval-auditor tính lại độc lập khớp. `detector.score_threshold` giữ 0.5, chọn trên LIDC validation. Ca tổng hợp tạo trước W1-4 không có cờ synthetic trong header: tạo lại trước khi dùng demo.


- 2026-12-27 (TN1, khóa ngưỡng trước khi chạy test; chỉ chọn trên VAL 29 ca, 1 ca bị tiền xử lý từ chối vì trùng lát): ngưỡng điểm RetinaNet **0.95** (F1 cao nhất 0.765: độ nhạy 0.825, precision 0.712; ở 0.5: 0.968 / 0.409). F1 còn đang tăng ở đỉnh lưới 0.05–0.95; vẫn theo luật đã định trước. Ngưỡng HU baseline **-500**. Ngưỡng Verifier giữ 0.5 / 0.3 (không điểm lưới nào tách tốt hơn mặc định). VAL: Dice MedSAM2 0.805, ngưỡng HU 0.780, hộp 0.411, đồng thuận bác sĩ 0.782; chỉ tính trên nốt bộ phát hiện tìm được.

- 2026-12-27 (TN1 test, chạy một lần ở acd9142; W2-1 **chờ duyệt**): MedSAM2 Dice 0.793, sai số 1.07 mm; ngưỡng HU 0.750 / 1.70; hộp 0.436 / 1.47; 111/128 nốt ghép được. eval-auditor: số tính lại khớp, không rò rỉ LUNA16/bệnh nhân; không được viết "MedSAM2 đạt/vượt bác sĩ" (dòng bác sĩ là từng cặp, không phải trần), không được viết precision giảm theo mức tin cậy (mức thấp chỉ 2 nốt). Chưa loại trừ MedSAM2 học trên LIDC.

- 2026-12-27 (TN2, W2-2 **chờ duyệt**): 200/200 ca, nửa test 100 ca: AUC nốt **0.446** (0.336-0.559), xơ 0.638 (0.534-0.752, nhưng nửa hiệu chỉnh 0.484, cả 200 ca 0.562: chưa kết luận được có tín hiệu); VRAM 3302 MB, ~3 s/ca. eval-auditor: số tính lại khớp, không rò rỉ. Đã kiểm: đối chứng dương tràn dịch AUC 0.930 (nửa hiệu chỉnh), voxel `valid` gốc = `valid_fixed`, code khớp tác giả. Không chỉnh prompt theo kết quả test. **Cần sinh viên quyết:** Verifier còn dùng xác suất nốt CT-CLIP không (đề xuất: bỏ đối chiếu nốt, giữ CT-CLIP để báo cáo TN2); hiện chưa đổi.

- 2026-12-28 (quyết định của sinh viên): duyệt TN1 (**kết quả sơ bộ**) và TN2 (**âm tính**, giữ nguyên số), tick W2-1, W2-2. Bỏ CT-CLIP khỏi đối chiếu nốt trong Verifier (thay đổi **sau** khi xem TN2; design.md 4.2.3); nốt không còn mức "cao". Giữ ngưỡng phát hiện 0.95 và mọi số TN1. Few-shot dùng **CT-FM**. `send_guideline_text` giữ tắt. TN1 theo cặp (MedSAM2 − ngưỡng HU): Dice +0.043 [+0.017, +0.067], đường kính -0.63 mm [-0.96, -0.26] (`eval/results/tn1_paired.md`). Các việc còn lại chờ sinh viên.
- 2026-12-28 (luật HU và hình thái, design.md 4.2.3; thêm **sau** khi xem TN1 test): đặc tả commit trước khi tính đặc trưng; ngưỡng khóa trên val (025576c): lấp đầy 0.15, độ dài 2.0, ngoài hộp 0.7 (73 phát hiện, kém chắc chắn). Test một lần: cao 0.73 (35/48), trung bình 0.79 (52/66), thấp 0.30 (7/23); cao − trung bình -0.059 [-0.198, +0.060] → **"cao" không tốt hơn "trung bình"**, không chỉnh lại. Số TN1 cũ không đổi. W4-1 tick lại. Quy tắc xơ của Verifier vẫn chưa cài.

## Ghi chú 27/12 (người dùng vắng 3–4 ngày; làm theo thứ tự, gặp quyết định thì ghi vào đây và làm việc khác)

**Hàng đợi** (đánh dấu khi xong; mỗi việc: kế hoạch ngắn → tự duyệt an toàn → test → /check → commit, không push):

- [x] W1-5: chạy lại rag_eval với đáp án đã đối chiếu, commit "data: cross-checked rag gold answers", tick.
- [x] W2-2 code (CT-CLIP, TN2): soát rồi commit.
- [x] Chuỗi GPU, mỗi việc một tmux có tee log, lần lượt: tiền xử lý LIDC → tóm tắt → TN1 VAL (chọn ngưỡng điểm RetinaNet, ngưỡng HU, ngưỡng Verifier; khóa; commit) → TN1 TEST đúng một lần → CT-RATE 200 ca theo lô 20 + eval TN2. Không tune trên test. Chạy từ git worktree ở commit đã khóa (`~/lung-vfm-runs/`). W2-1, W2-2 chỉ ghi "chờ duyệt", không tick.
- [ ] W4-1, W4-2 (Gemini thật chỉ 1 smoke test ≤5 lượt, chỉ gửi JSON; Writer dùng phản hồi Critic; đọc run_config; review() kiểm trạng thái; SQLite), W4-3. Tick nếu /check sạch.
- [x] Chuẩn bị W3-1: chia 20 ca OSIC sạch 10/10 (seed 0, `configs/splits/osic_tn3.json`); mask nháp MedSAM2 CHỈ cho 10 ca train; `docs/labeling_guide.md`; script chuyển sang nnU-Net. Không gán nhãn thay.
- [x] W3-2 code (chưa train): 2–3 bộ trích đặc trưng, đo VRAM/thời gian, script few-shot và nnU-Net; không chọn thay.
- [ ] W5-3 TN5 code; chạy thử LLM fake; Gemini thật tối đa 100 lượt, có tiếp tục được; kết quả ghi "chạy thử, chờ duyệt".
- [x] W5-2 Docker cục bộ (không khóa, không dữ liệu trong image).
- [x] W6-1 script hình/bảng (`reports/figures/`, gitignored) + `docs/report_draft.md` (chỉ số trong `eval/results/`, thiếu thì [chờ kết quả]).
- [x] Bản tóm tắt cuối: đã xong, kết quả số, lỗi, việc chờ duyệt, đề xuất tiếp.

### Tóm tắt cho sinh viên (27/12)

**Đã xong** (đã commit; `~/autopush.sh` của bạn tự push mỗi 30 phút):
W1-4, W1-5, W4-1 (tick). Code W2-1, W2-2 + chạy TN1, TN2 (duyệt và tick ngày 28/12). W4-2, W4-3 (code xong, chưa tick).
Chuẩn bị W3-1 (chia 10/10, mask nháp 10 ca train, `docs/labeling_guide.md`). Code W3-2, W5-3, W5-2, W6-1,
`docs/report_draft.md`.

**Số chính** (chi tiết ở `eval/results/`):
- TN1 test 63 ca: Dice MedSAM2 0.793, ngưỡng HU 0.750, hộp 0.436; sai số đường kính 1.07 / 1.70 / 1.47 mm; 111/128 nốt.
- TN2 test 100 ca: AUC nốt 0.446 (không hơn ngẫu nhiên), xơ 0.638 (không lặp lại ở nửa hiệu chỉnh: 0.484).
- RAG 30 câu: rrf_rerank top-1 0.50, top-3 0.67, recall@3 0.93.
- Ca LIDC thật chạy đầu–cuối (LLM giả), 2 nốt, có thùy, duyệt được.
- Bộ trích đặc trưng: CT-FM 820 MB VRAM, lưới 28³; VoxelFM 600 MB, lưới 8³.
- Mask nháp TN3: 3/10 ca train rỗng (case-37c906102f49, case-76690b3fca86, case-792c6000c6ed), tô tay từ đầu.

**Chưa đạt / lỗi còn lại:**
- Gemini: 503/504 chập chờn rồi **hết hạn mức 429** sau 28/100 lượt; TN5 với Gemini chỉ có 3 lần chạy sạch trên 1 ca, chưa cấy lỗi nào (`eval/results/tn5_gemini.md`). Chạy tiếp khi có hạn mức; cân nhắc hạn mức/gói của khóa và `llm.min_interval_s`. API báo phiên bản `gemini-3.6-flash` khi gọi `gemini-3.5-flash`: ghi đúng tên này trong báo cáo.
- Docker chưa build (Docker Desktop tắt; image sẽ nằm trên ổ C gần đầy).
- W4-3 chưa thử bằng trình duyệt với ca thật.
- Bộ phát hiện chọn patch theo VRAM còn trống (448x448x192 khi chạy trong ứng dụng, 384x384x160 trong TN1): kết quả
  ứng dụng có thể khác TN1. Nên giải phóng mô hình giữa các công cụ.
- Ba series LIDC bị từ chối do trùng vị trí lát.

**Chờ bạn quyết** (mục 1-3 và 7 của danh sách cũ đã quyết ngày 28/12):
1. Tự kiểm 30 đáp án RAG; chọn ngưỡng "không tìm thấy".
2. Làm tròn mm theo Lung-RADS trong Writer/Critic (đụng dung sai ±0.1).
3. Ánh xạ texture LIDC → `nodule_type`; MedSAM2 có huấn luyện trên LIDC không (hỏi tác giả).
4. (Đã cài ngày 28/12.) Có giữ mức "cao" hay không, khi nó không chính xác hơn "trung bình".

**Đề xuất tiếp:** gán nhãn TN3 (10 ca train rồi 10 ca test) vì không ai làm thay được; chuẩn bị `eval/e2e_cases.jsonl` cho TN5.
