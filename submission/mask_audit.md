# Mask audit · A-0002 · decision 3/4

Người dùng: Lo lx-0260 bi tre, doi sang xe khac phu hop giup toi.

## Phần được tính loss (37 / 1194 token)

```text
<tool_call>
{"name": "assign_vehicle", "arguments": {"shipment_id": "LX-0260", "vehicle_id": "XL-89"}}
</tool_call><|im_end|>
```

## Phần bị loại khỏi loss (trích)

```text
"customer_id": "C-002", "origin_hub": "CT1", "dest_city": "Cần Thơ", "status": "in_transit", "cold_chain": 0, "weight_kg": 1800, "promised_date": "2027-03-13", "vehicle_id": "XL-90"}
</tool_response><|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "find_vehicles", "arguments": {"hub": "CT1", "vehicle_type": "truck", "min_capacity_kg": 1800}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
[{"vehicle_id": "XL-89", "type": "truck", "capacity_kg": 3000}, {"vehicle_id": "XL-87", "type": "truck", "capacity_kg": 5000}]
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>


```

| Kiểm tra | Kết quả |
|---|---|
| Tool result có bị tính loss không | False |
| Prompt lúc inference là prefix của text training | True |
| Số token supervised theo mode | {'decision': 37, 'all-assistant': 106, 'everything': 1194} |
| Render cả trajectory: số lượt có prefix đúng | 1/4 |

## Nhận xét của bạn

Ở chế độ `decision`, toàn bộ phần context gồm system prompt (5 luật vận hành và 6 tool schema), câu hỏi người dùng, các lượt assistant trước đó, các khối `<tool_response>` và generation prompt (`<think>\n\n</think>\n\n`) đều bị gán nhãn `-100` để loại khỏi hàm loss; chỉ duy nhất 37 / 1,194 token (3.1%) của quyết định cuối `<tool_call>…</tool_call><|im_end|>` được tính loss. Tool result tuyệt đối không được tính loss vì đó là dữ liệu do môi trường/database trả về chứ không phải phát ngôn của model; nếu tính loss lên nó (như chế độ `everything` với 1,194/1,194 token), gradient sẽ bị loãng bởi gần 97% token ngữ cảnh và nghiêm trọng hơn là dạy model tự bịa (hallucinate) cả phần `<tool_response>` thay vì dừng ở `<|im_end|>` để chờ hệ thống thực thi tool. Việc kết thúc span supervised bằng đúng stop token `<|im_end|>` giúp model học cách dừng gọn sau đúng một tool call, đồng thời `prompt_alignment = True` xác nhận prompt lúc inference là tiền tố chính xác của chuỗi huấn luyện. Ngoài ra, kết quả `position_check` chỉ đạt 1/4 lượt khớp prefix khi render gộp cả trajectory vì template Qwen3 chỉ chèn khối `<think>\n\n</think>\n\n` rỗng trước lượt assistant cuối cùng, nên việc tách mỗi quyết định thành một dòng riêng (mode `decision`) thay vì `all-assistant` (106 token) là bắt buộc để tránh lệch phân phối giữa lúc train và lúc suy luận.
