# LAB 21 · Báo cáo (1 trang)

Nhóm: Nguyễn Tấn Châu (cá nhân · MSSV `2A202603846` · Lớp `L3B`) · Máy: Google Colab Tesla T4 GPU (16 GB VRAM) · Adapter: `live` do học viên tự train (`adapters/n21-lora`)
Đường: LogiX (mặc định · full 60 dev task/contract) · Model: `Qwen/Qwen3-0.6B`
Repo: `K5-L3B-Track3-Day21-NguyenTanChau-2A202603846-LoRASFT` · Thành viên và đóng góp: xem `TEAM.md`
Link adapter / GGUF: https://drive.google.com/drive/folders/1p4V0YPnn17ZsP9dXuwo7uNgXNMGpggJD?usp=sharing · Công cụ AI đã dùng: Antigravity (AI coding assistant hỗ trợ chuẩn bị notebook Colab, tối ưu cấu hình `llama-server` cho T4 `sm_75`, viết script Bonus 1 cô lập và biên tập báo cáo; toàn bộ quá trình train/eval/export và số liệu đều chạy `live` trên Colab T4, không tạo hay chỉnh sửa số liệu)

## 1 · Mask audit

Trên dòng mẫu `A-0002` (quyết định 3/4), chỉ **37 / 1,194 token (3.1%)** của quyết định cuối (`<tool_call>…</tool_call><|im_end|>`) được tính loss ở chế độ `decision`, so với 106 token ở `all-assistant` và 1,194 token ở `everything`. Toàn bộ system prompt, 6 tool schema, câu hỏi người dùng, lượt assistant trước, khối `<tool_response>` và generation prompt `<think>\n\n</think>\n\n` đều bị loại (`tool_results_supervised = False`, `prompt_alignment_ok = True`) để model không học tự bịa observation của database và không bị lệch prefix (render cả trajectory chỉ khớp 1/4 lượt do template Qwen3 chỉ chèn khối think rỗng ở lượt cuối).

## 2 · Train

Config: Contract A (`tool`), LoRA `r = 16`, `α = 32`, `dropout = 0.05`, `target_modules = all-linear` (`10,092,544 / 606,142,464` tham số = `1.67%`), `lr = 2e-4` (cosine, 10 warmup steps), `epochs = 1.0`, effective batch `8` (`batch 2 × accum 4`), `fp16` AMP, `seed = 21` · rows: `1,040` (lọc `1,058` → `782` checker PASS → `727` dedupe → `1,040` dòng tool-call; `34,400 / 1,118,648` token supervised = `3.08%`; tách theo `task_id` 360 train / 60 dev, `assert_no_leak` PASS) · thời gian: `11.3` phút (`676.0s`, 130 bước).
Training loss giảm mượt từ `0.6449` (bước 5) xuống `0.0125` (bước 30) và kết thúc ở `0.0055` (bước 130), cho thấy adapter hội tụ nhanh trên dữ liệu train; tuy nhiên không dùng loss để kết luận vì loss chỉ đo teacher-forcing từng quyết định trên tập train và không phản ánh độ chính xác end-to-end nhiều lượt trên dev hay tác động lên contract không được train.

## 3 · Base vs adapted trên cùng dev task IDs (60 dev task/contract, k = 3, T = 0.7, toàn bộ `live`)

| | prompt | pass^1 | pass^k | format | prompt tok/call | tokens / solved |
|---|---|---:|---:|---:|---:|---:|
| base (zero-shot) | `zero` | 0.11 | 0.07 | 1.00 | 947 | 15714 |
| base (prompt tốt nhất) | `few` | 0.28 | **0.25** | 1.00 | 1917 | 14207 |
| adapted (`n21-lora`, `live`) | `zero` | 0.92 | **0.87** | 1.00 | 1050 | 3576 |
| regression: contract B (`sql`) | base → adapted (`few`) | 0.28 → 0.33 | **0.17 → 0.22** (`+0.05`) | 0.67 → 0.96 | 471 → 471 | 1816 → 1534 |

*(Số chính xác 4 chữ số thập phân trong `results/compare.json`: `pass^k` Contract A `0.2500 → 0.8667`; regression SQL `0.1667 → 0.2167`, `delta = +0.0500`.)*

Kết luận: LoRA SFT **thắng vượt trội** prompt tốt nhất của base (`few`, 4 ví dụ) trên Contract A (`tool`): `pass^k` tăng **+0.62** (`0.25 → 0.87`, gấp 3.47× độ ổn định cả 3 lượt) đồng thời giảm **~4.0×** chi phí `tokens / solved` (`14,207 → 3,576`, tiết kiệm 74.8%) nhờ bỏ 4 ví dụ khỏi prompt (`1,917 → 1,050` prompt tok/call) và cắt giảm số trial hỏng từ 130/180 xuống 14/180 (còn chủ yếu 11 lượt `số xe bị đổi trạng thái = 0, cần 1`). Trên Contract B không được train (`sql`, cùng prompt `few`), adapter **không làm hỏng** mà tăng nhẹ `pass^k` từ `0.17 → 0.22` (`+0.05`), chủ yếu nhờ cải thiện kỷ luật format khối ```` ```sql ```` (`format`: `0.67 → 0.96`, lỗi format giảm từ 59 xuống 7/180 lượt). Đổi lại là chi phí huấn luyện một lần (`11.3` phút trên T4) và sự nhạy cảm với cấu hình chat template khi phục vụ.

## 4 · Export GGUF (`llama-server --jinja`, tag `b12977`, cùng 60 dev task, k = 3)

| file | MB | pass^1 | pass^k | format | tokens / solved |
|---|---:|---:|---:|---:|---:|
| trước export (HF) | — | 0.92 | 0.87 | 1.00 | 3576 |
| `n21-f16.gguf` | 1198.2 | 0.91 | 0.85 | 1.00 | 3648 |
| `n21-Q8_0.gguf` | 639.4 | 0.89 | 0.85 | 1.00 | 3684 |
| `n21-Q4_K_M.gguf` | 396.7 | 0.76 | 0.65 | 1.00 | 4101 |

Chat template được nhúng đầy đủ trong file GGUF (`template_in_gguf = True`, `same_task_ids = True`). Hai bản `n21-f16.gguf` và `n21-Q8_0.gguf` giữ gần trọn chất lượng (`pass^k = 0.85`, chỉ chênh `−0.02` so với HF `0.87` trong biên độ nhiễu sampling ở `T = 0.7`), nên **`Q8_0` (639.4 MB)** là lựa chọn triển khai tối ưu (nhẹ hơn 46.6% so với `f16`, không mất điểm). Ngược lại, nén 4-bit **`Q4_K_M` (396.7 MB)** làm `pass^k` tụt mạnh **−0.20** (`0.85 → 0.65`; lỗi đổi xe tăng từ 12 lên 26 lượt và lỗi chọn sai loại xe tăng từ 2 lên 5 lượt) dù `format` vẫn `1.00` — khẳng định model nhỏ 0.6B rất nhạy với lượng tử hoá 4-bit và luôn cần chấm round-trip sau export.

### Bonus (+2đ) · Thử export với `--no-template-kwargs` (`results/bonus/bonus_no_template_kwargs.json`)

| file | MB | pass^k (có `enable_thinking=false`) | pass^k (`--no-template-kwargs`) | Δ pass^k | format (no-kw) | avg ctok/trial (có → bỏ kw) | tok/solved (no-kw) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `n21-f16.gguf` | 1198.2 | 0.85 | 0.22 | −0.63 | 0.90 | 101.4 → 219.8 | 4880 |
| `n21-Q8_0.gguf` | 639.4 | 0.85 | 0.17 | −0.68 | 0.88 | 101.2 → 217.9 | 5176 |
| `n21-Q4_K_M.gguf` | 396.7 | 0.65 | 0.20 | −0.45 | 0.91 | 94.9 → 239.9 | 5170 |

Khi không gửi `enable_thinking=false` trên cùng 60 dev task (`same_task_ids_as_export = True`), `pass^k` sụp đổ **−0.45 đến −0.68** trên cả 3 file GGUF mà server không hề báo lỗi. Nguyên nhân kép: (1) lệch phân phối prefix train–inference do adapter được train sau khối `<think>\n\n</think>\n\n` rỗng nhưng khi suy luận `llama-server --jinja` bật lại chế độ thinking mặc định của Qwen3; (2) model tiêu tốn gấp hơn 2 lần token output để suy luận (`~101 → ~218–240` completion token/trial) và thường chạm trần `max_tokens=160`/lượt trước khi ra câu trả lời/tool call — khiến lỗi `"không có câu trả lời cuối"` chiếm **109/118** lượt hỏng ở `f16`, **112/122** ở `Q8_0` và **97/113** ở `Q4_K_M`.

## 5 · Điều tôi chưa chắc

- **Quy mô & tính tổng quát:** Bộ đánh giá gồm 60 dev task/contract trên thế giới synthetic LogiX-VN (`seed = 21`) nên chưa kiểm chứng khả năng tổng quát với ngôn ngữ tự nhiên đa dạng hoặc lỗi API ngoài template; ngoài ra chưa thử `--many` (12-shot) cho base nên chưa rõ many-shot có thu hẹp thêm khoảng cách so với `few` (4-shot) hay không.
- **Biến động thực nghiệm:** Chỉ huấn luyện một cấu hình với một seed (`seed = 21`) và đo ở `k = 3`, `T = 0.7`, nên chênh lệch nhỏ như `0.87` (HF `fp32`) vs `0.85` (GGUF `f16`/`Q8_0`) có thể chịu ảnh hưởng của phương sai lấy mẫu cũng như khác biệt precision/backend.
- **Môi trường & phạm vi Bonus:** Trên Colab T4, gói prebuilt `llama.cpp b12977` CUDA 12.8 ban đầu bị fallback về CPU nên đã biên dịch đúng tag `b12977` cho kiến trúc `sm_75` và chạy GPU (`-ngl 99 -fa on -c 16384 -np 8`) để hoàn tất đánh giá `live` trên đủ 60 dev task; chỉ thực hiện Bonus 1 (`--no-template-kwargs`) và không chạy Bonus 2–3 do giới hạn thời gian GPU trong ngày.
