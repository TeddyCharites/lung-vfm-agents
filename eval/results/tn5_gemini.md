# TN5 – chạy thử với Gemini, dừng do hết hạn mức (429), chờ duyệt

1 ca, seed 0, LLM: gemini-3.5-flash gemini-3.6-flash. Kết quả mô hình ảnh được tính một lần và dùng chung cho mọi cấu hình, nên thời gian dưới đây không gồm mô hình ảnh.

Một lỗi là “bắt được” khi có lỗi Critic hoặc cờ Verifier chỉ đúng lỗi đó trước khi bác sĩ duyệt, hoặc bản nháp cuối không còn lỗi. A1 và AM−C vẫn chạy kiểm tra bằng code để hiển thị và chặn duyệt, nhưng không tính là phát hiện vì chúng đã bỏ Critic.

Số lỗi bắt được / số lần cấy được:

| Cấu hình | wrong_value | swapped_values | wrong_unit | missing_section | dropped_nodule | sạch: Critic báo | sạch: cờ thiếu mask |
|---|---|---|---|---|---|---|---|
| A1 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/1 | 0/1 |
| AM | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/1 | 0/1 |
| AM−V | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/1 | 0/1 |
| AM−C | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |

Trung vị (tứ phân vị) mỗi lần chạy:

| Cấu hình | giây (tác tử) | giây LLM | token vào | token ra |
|---|---|---|---|---|
| A1 | 152.91 (152.91–152.91) | 152.86 (152.86–152.86) | 1208.00 (1208.00–1208.00) | 608.00 (608.00–608.00) |
| AM | 247.53 (247.53–247.53) | 247.49 (247.49–247.49) | 1523.00 (1523.00–1523.00) | 456.00 (456.00–456.00) |
| AM−V | 137.34 (137.34–137.34) | 137.30 (137.30–137.30) | 1438.00 (1438.00–1438.00) | 437.00 (437.00–437.00) |
| AM−C | - | - | - | - |

**Chưa dùng được làm kết quả:** chỉ 3 lần chạy sạch trên 1 ca tổng hợp, chưa cấy được lỗi nào (cột 0/0). Đã dùng 28/100
lượt gọi (tính cả 12 lượt ước lượng của lần bị cắt); 12 lượt lỗi được ghi log: 9 lỗi 429, 2 lỗi 503, 1 lỗi 504.
Mỗi lần chạy mất 137-248 giây, gồm cả thời gian chờ thử lại. API báo phiên bản `gemini-3.6-flash` khi gọi
`gemini-3.5-flash`. Chạy tiếp (không chạy lại phần đã xong):
`LLM_MODE=gemini uv run python eval/tn5_agents.py run --llm gemini --max-calls 100`
