# Chạy bằng Docker và trên RunPod

Trạng thái: **chưa build, chưa chạy thử** (máy phát triển chưa bật Docker trong WSL; chưa tạo Pod).

## A. Docker trên máy có GPU NVIDIA

Cần Docker + NVIDIA Container Toolkit (trên Windows: Docker Desktop, bật *Settings → Resources → WSL integration*).
Lưu ý: image có PyTorch CUDA nên nặng vài GB, và Docker Desktop mặc định lưu trên ổ C (đang gần đầy). Chuyển
*Disk image location* sang ổ E trước khi build.

```bash
export GRADIO_USER=... GRADIO_PASSWORD=...            # bắt buộc
export HOST_DATA_DIR=$HOME/datasets HOST_STORAGE_DIR=$HOME/lung-vfm-storage
docker compose up --build
```

Giao diện: http://localhost:7860. API: http://localhost:8000/docs. Cổng chỉ mở trên `127.0.0.1`.
Image không chứa khóa, dữ liệu hay trọng số (`.dockerignore` chỉ cho phép mã nguồn và cấu hình).

## B. RunPod

Một Pod vốn đã là container nên không chạy `docker compose` bên trong; cài trực tiếp bằng `uv`.

1. Nạp tiền (khoảng 10 USD), bật MFA. Tạo Pod mẫu **PyTorch 2.8 / CUDA 12.8**, GPU RTX A5000 24 GB hoặc A40 48 GB,
   gắn volume bền tại `/workspace`.
2. Đưa mã lên Pod: clone repo (nếu bạn đã push) hoặc `scp` một bản `git archive`. Không copy `.env` qua email hay chat.
3. Cài:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
cd /workspace/lung-vfm-agents
export UV_PROJECT_ENVIRONMENT=/workspace/venv DATA_DIR=/workspace/data STORAGE_DIR=/workspace/storage
export TORCH_HOME=/workspace/data/torch
uv sync --extra data
```

4. Khóa API đặt bằng biến môi trường của Pod (mục *Environment Variables*), không ghi vào file trong repo.
5. Tải mô hình (script trong `scripts/`, đã ghim phiên bản) và chỉ tải dữ liệu công khai cần cho thí nghiệm.
6. Giao diện: đặt `GRADIO_USER`, `GRADIO_PASSWORD`, `GRADIO_SERVER_NAME=0.0.0.0`, mở cổng HTTP 7860/8000.
   Ứng dụng từ chối nghe trên `0.0.0.0` nếu thiếu mật khẩu; API cũng chỉ có mật khẩu khi hai biến này được đặt.
7. Việc chạy lâu: chạy trong `tmux`, ghi log bằng `tee`.
8. **Xong thì Stop/Terminate Pod.** Volume bền vẫn tính phí; xóa khi không cần.

Không đưa ảnh bệnh nhân thật lên cloud; chỉ dùng ca công khai đã ẩn danh hoặc ca tổng hợp.
