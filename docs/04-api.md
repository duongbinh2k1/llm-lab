# 04. API

Tiền tố `/api`. JSON, tên trường `snake_case`. Swagger tự sinh ở `/api/docs`. Không có xác thực (xem [05](05-execution-security.md): chỉ nhận localhost).

## Học tập (đọc)

| Method | Đường dẫn | Trả về |
|---|---|---|
| GET | `/dashboard` | Tiến độ tổng, số bài xong, milestone, streak, hoạt động 14 ngày, bài đang dở (`resume`), bài kế tiếp (`next_up`). Mọi lần ghi nhận (đánh dấu đã đọc, trả lời quiz, `check`, kể cả sai) đều tính là hoạt động trong ngày: streak đo sự đều đặn, không đo kết quả. `resume` là bài chưa xong có lần thử gần nhất |
| GET | `/roadmap` | Phases → sections, mỗi section có `status` (`outline`/`not_started`/`in_progress`/`done`) và `progress` |
| GET | `/modules/{module}` | Module, danh sách bài kèm trạng thái, milestone kèm `done` |
| GET | `/modules/{module}/lessons/{lesson}` | Bài đầy đủ: lý thuyết, câu hỏi (đã bỏ đáp án), bài tập (file starter), tiến độ, bài trước/sau |

`progress` luôn có dạng `{done, total, percent}`.

## Ghi tiến độ

| Method | Đường dẫn | Body | Kết quả |
|---|---|---|---|
| POST | `/modules/{m}/lessons/{l}/read` | - | 204 |
| PUT | `/modules/{m}/milestones/{index}` | `{done: bool}` | 204 |

## Thực hành

| Method | Đường dẫn | Body | Trả về |
|---|---|---|---|
| POST | `/modules/{m}/lessons/{l}/questions/{q}/answer` | `{answer: any}` | `{correct, explanation, reveal, attempts}` |
| POST | `/modules/{m}/lessons/{l}/exercises/{e}/run` | `{files: {tên: nội dung}}` | `ProcessResult` |
| POST | `/modules/{m}/lessons/{l}/exercises/{e}/check` | `{files: ...}` | `{passed, report, attempts}` |
| GET | `/modules/{m}/lessons/{l}/exercises/{e}/hints/{index}` | - | `{hint}` |
| GET | `/modules/{m}/lessons/{l}/exercises/{e}/solution` | - | `{files}` |
| POST | `/scratch/run` | `{language, code}` | `ProcessResult` |

Hình dạng `answer` theo loại câu hỏi:

| Loại | `answer` |
|---|---|
| `single` | chỉ số lựa chọn (số nguyên) |
| `multi` | danh sách chỉ số |
| `numeric` | số hoặc chuỗi người dùng gõ |
| `text`, `code_output` | chuỗi |
| `ordering` | danh sách id item theo thứ tự người học sắp (id lấy từ `items[].id`) |
| `matching` | `{ "<id vế trái>": <id vế phải> }` |

`reveal` là đáp án đúng ở dạng UI dùng được, chỉ gửi **sau** khi đã trả lời.

**Tiến độ chỉ được ghi từ các endpoint `answer`, `check`, `read`, `milestones`.** `run` và `scratch/run` không ảnh hưởng tiến độ.

### `ProcessResult`

```json
{ "returncode": 0, "stdout": "...", "stderr": "...", "duration_ms": 123, "timed_out": false }
```

### `CheckReport`

```json
{
  "passed": false,
  "tests": [ { "name": "test_large_input", "passed": false, "message": "AssertionError ..." } ],
  "build_error": null,
  "process": { "...": "ProcessResult" }
}
```

`build_error` có giá trị khi C++ không biên dịch được; lúc đó `tests` rỗng.

## Ghi chú

| Method | Đường dẫn | Body | Trả về |
|---|---|---|---|
| GET | `/notes` | - | `{notes: [{ref, body, updated_at}]}` |
| GET | `/notes/{m}/{l}` | - | `{body}` |
| PUT | `/notes/{m}/{l}` | `{body}` | 204 (body rỗng = xóa ghi chú) |

## Hệ thống

| Method | Đường dẫn | Trả về |
|---|---|---|
| GET | `/system` | Python, CPU, RAM, GPU (`nvidia-smi`), PyTorch/CUDA, g++/nvcc/cmake. Cache 15 giây. `cpu_count`, `memory_total_mb` là của máy (trong container: của VM); `cpu_limit`, `memory_limit_mb` là giới hạn của container đọc từ cgroup v2 (`cpu.max`, `memory.max`, lấy mức chặt nhất trên đường từ cgroup của tiến trình lên gốc), `null` khi không có giới hạn hoặc không đọc được (macOS, cgroup v1) |
| GET | `/system/gpu` | `{gpus: [{index, name, utilization_percent, memory_used_mb, memory_total_mb, temperature_c, power_w, power_limit_w}]}`, một lần `nvidia-smi --query-gpu`; trường GPU không báo thì `null`; không có `nvidia-smi`, hoặc nó lỗi/quá giờ (ghi log cảnh báo), thì `gpus` rỗng. Cache 1 giây, đóng dấu thời gian sau khi đọc xong |
| GET | `/health` | `{status, question_types, runners}` |
| WS | `/terminal` | Shell tương tác (xem dưới) |

### WebSocket `/terminal`

- Server → client: **bytes** thô từ pty (đưa thẳng vào xterm.js).
- Client → server: **text**; chuỗi thường là phím gõ; chuỗi JSON `{"resize":[cols,rows]}` để đổi kích thước.
- Mỗi kết nối một shell riêng (`LAB_SHELL`, mặc định `/bin/bash`) trên pty, chạy trong `workspace/`, `TERM=xterm-256color`. Kích thước ban đầu 80x24; client gửi `resize` ngay khi mở.
- Một chuỗi là object JSON có khóa `resize` thì là lệnh điều khiển, không bao giờ được gõ vào shell; nếu sai (số ngoài 1–1000 cột, 1–500 dòng, sai kiểu, thừa khóa) thì bị bỏ qua. Mọi chuỗi khác là phím gõ. Frame nhị phân từ client bị bỏ qua.
- Input chưa được đọc tối đa 1 MiB (dán khối lớn vào chương trình không đọc stdin); quá mức thì phần mới bị bỏ và server in dòng `[lab] input dropped…` vào terminal.
- Đóng kết nối thì shell bị dọn: SIGHUP như khi đóng cửa sổ terminal, sau 1 giây SIGKILL; rồi SIGKILL mọi tiến trình còn trong session của shell (xem [05](05-execution-security.md), "Terminal"). Shell tự thoát (kể cả khi job nền còn giữ pty) thì kết nối đóng.
- Mã đóng: `1000` shell đã thoát; `1013` đã mở đủ `LAB_MAX_TERMINALS` terminal (mặc định 4), thử lại sau; `1011` không mở được shell (thiếu `workspace/`, hết pty), lý do ở `reason`; `1008` Host/Origin bị middleware chặn.
- Số terminal đếm trong một tiến trình: chạy uvicorn một worker (mặc định của `make dev` và container).

## Lỗi

| HTTP | Khi nào | Nguồn |
|---|---|---|
| 404 | Module, bài, bài tập, câu hỏi, gợi ý, lời giải không tồn tại | `NotFound` |
| 422 | Id sai định dạng, file không được phép sửa, đường dẫn bất hợp pháp, ngôn ngữ/loại câu hỏi không hỗ trợ | `InvalidInput` |
| 400 | Lỗi nghiệp vụ khác | `LabError` |
| 500 | File nội dung hỏng (YAML sai, sai schema). Lỗi của tác giả, không phải của client; `detail` nói rõ file và trường | `ContentError` |
| 403 | Host hoặc Origin không phải localhost | middleware |

Thân lỗi: `{"detail": "thông điệp"}`. Service ném lỗi domain; việc ánh xạ sang HTTP làm ở `main.py`, đúng một chỗ.

## Quy ước khi thêm endpoint

- Danh từ số nhiều, lồng theo sở hữu: `/modules/{m}/lessons/{l}/...`.
- Đọc = `GET` (không tác dụng phụ); ghi tiến độ = `POST`/`PUT` trả 204 nếu không có gì để trả.
- Router khai báo `response_model` bằng DTO ở `domain/views.py`; không trả dict tự do.
- Không thêm logic vào router; thêm vào service.
