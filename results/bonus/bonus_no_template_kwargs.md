# Bonus 1 (+2đ) · Export GGUF với `--no-template-kwargs`

Số dev task: **60** (k = 3, T = 0.7, `same_task_ids_as_export = True`).

| File | MB | pass^k (có `enable_thinking=false`) | pass^k (`--no-template-kwargs`) | Δ pass^k | pass^1 (no-kw) | format (no-kw) | avg ctok/trial | tok/solved (no-kw) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `n21-f16.gguf` | 1198.2 | 0.85 | 0.22 | -0.63 | 0.34 | 0.90 | 219.8 | 4880 |
| `n21-Q8_0.gguf` | 639.4 | 0.85 | 0.17 | -0.68 | 0.32 | 0.88 | 217.9 | 5176 |
| `n21-Q4_K_M.gguf` | 396.7 | 0.65 | 0.20 | -0.45 | 0.37 | 0.91 | 239.9 | 5170 |

## Chi tiết chạy (`--no-template-kwargs`)

| run | contract | mode | pass^1 | pass^k | format | prompt tok/call | tok/solved | label |
|---|---|---|---|---|---|---|---|---|
| n21-f16.gguf (no-kw) | tool | zero | 0.34 | 0.22 | 0.90 | 946 | 4880 | live |
| n21-Q8_0.gguf (no-kw) | tool | zero | 0.32 | 0.17 | 0.88 | 949 | 5176 | live |
| n21-Q4_K_M.gguf (no-kw) | tool | zero | 0.37 | 0.20 | 0.91 | 959 | 5170 | live |
