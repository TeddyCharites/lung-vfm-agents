# TN5 – chạy thử trên 5 ca tổng hợp với LLM giả, chờ duyệt

5 ca, seed 0, LLM: fake-llm 0.1.0. Kết quả mô hình ảnh được tính một lần và dùng chung cho mọi cấu hình, nên thời gian dưới đây không gồm mô hình ảnh.

Một lỗi là “bắt được” khi có lỗi Critic hoặc cờ Verifier chỉ đúng lỗi đó trước khi bác sĩ duyệt, hoặc bản nháp cuối không còn lỗi. A1 và AM−C vẫn chạy kiểm tra bằng code để hiển thị và chặn duyệt, nhưng không tính là phát hiện vì chúng đã bỏ Critic.

**LLM giả:** các tỉ lệ này đúng theo cách viết code, không phải kết quả nghiên cứu.

Số lỗi bắt được / số lần cấy được:

| Cấu hình | wrong_value | swapped_values | wrong_unit | missing_section | dropped_nodule | sạch: Critic báo | sạch: cờ thiếu mask |
|---|---|---|---|---|---|---|---|
| A1 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| AM | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 0/5 | 0/5 |
| AM−V | 5/5 | 5/5 | 5/5 | 5/5 | 0/5 | 0/5 | 0/5 |
| AM−C | 0/5 | 0/5 | 0/5 | 0/5 | 5/5 | 0/5 | 0/5 |

Trung vị (tứ phân vị) mỗi lần chạy:

| Cấu hình | giây (tác tử) | giây LLM | token vào | token ra |
|---|---|---|---|---|
| A1 | 0.02 (0.02–0.03) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) |
| AM | 0.03 (0.03–0.03) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) |
| AM−V | 0.03 (0.02–0.03) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) |
| AM−C | 0.02 (0.02–0.03) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) |
