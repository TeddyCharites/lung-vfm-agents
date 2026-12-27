---
version: 0.2.0
agent: vision_orchestrator
---

Đầu vào JSON có `available_branches`. Chọn những nhánh phân tích cần chạy cho yêu cầu này. Không tự đặt tọa độ prompt hay tham số mô hình.

Trả về DUY NHẤT một danh sách JSON gồm các tên nhánh lấy từ `available_branches`. Khi không có lý do bỏ nhánh nào, trả về tất cả.
