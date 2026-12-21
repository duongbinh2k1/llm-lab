# 10. Kiểm thử và chất lượng

Nội dung học sai còn tệ hơn không có nội dung: người học tin vào nó. Vì vậy chất lượng nội dung được kiểm tra **tự động** như code.

## Các lớp kiểm thử

| Lớp | Công cụ | Kiểm tra gì | Khi nào chạy |
|---|---|---|---|
| Unit backend | pytest | Grader, parser số, `safe_join`, ref, tính tiến độ, streak | mỗi commit |
| Tích hợp backend | pytest + `TestClient` của FastAPI + thư mục nội dung/DB tạm | Luồng đầy đủ qua API: trả lời câu hỏi, check bài, tiến độ tăng, 404/422/403 | mỗi commit |
| Runner | pytest | Python và C++: pass, fail, lỗi biên dịch, timeout, output quá dài | mỗi commit (C++ cần `g++`) |
| **Nội dung** | `python -m app.tools.verify_content` | Xem bên dưới | mỗi commit đụng `content/` |
| Frontend unit | Vitest + Testing Library | Component câu hỏi, registry, markdown directive, hook dữ liệu | mỗi commit |
| E2E (tùy chọn) | Playwright | Làm một bài từ đầu đến cuối trên container thật | trước khi phát hành |

## `verify_content`: kiểm tra nội dung

Công cụ dòng lệnh ở `backend/app/tools/verify_content.py`. Trả mã thoát khác 0 nếu có lỗi. Đây là lớp quan trọng nhất; nó cho phép viết nội dung mà không sợ làm hỏng gì.

**Cấu trúc**
- Mọi file YAML parse được và khớp model trong `domain/content.py`.
- Id đúng định dạng slug và trùng tên thư mục.
- Mọi `module:` trong `roadmap.yaml` trỏ tới module tồn tại; mọi `lessons:` trong `module.yaml` trỏ tới bài tồn tại; mọi `exercises:` trong `lesson.yaml` trỏ tới bài tập tồn tại; `prerequisites` trỏ tới module có thật và không tạo vòng.
- Không có id trùng trong cùng phạm vi; không có thư mục bài/bài tập "mồ côi" ngoài danh sách (cảnh báo).
- Mọi directive `:::question <id>`, `:::exercise <id>`, `:::widget <tên>` trong `theory.md` trỏ tới thứ tồn tại.

**Câu hỏi**
- `type` có grader đã đăng ký.
- `grader.validate()` không trả lỗi (đáp án hợp lệ, đủ lựa chọn...).
- Có `explanation` không rỗng.
- Với `single`/`multi`: không có hai lựa chọn giống hệt nhau.
- Mỗi bài có ít nhất một câu hỏi; cảnh báo nếu một bài chỉ dùng một loại câu hỏi.

**Bài tập** (phần có giá trị nhất)
- Mọi file trong `files:` có trong `starter/`; `entry` và `test_entry` tồn tại.
- Có `tests/` và `solution/`.
- **Chạy starter qua test: phải FAIL.** (Starter đã pass nghĩa là bài tập vô nghĩa.)
- **Chạy solution qua test: phải PASS toàn bộ.** (Lời giải không qua test nghĩa là test hoặc lời giải sai.)
- Chạy solution **ba lần**: phải pass ba lần (phát hiện test hiệu năng/ngẫu nhiên không ổn định).
- Test có ít nhất 2 ca; mỗi ca có tên nói lên điều nó kiểm tra.
- Với `benchmark`: test phải so sánh với baseline cùng lần chạy, không dùng ngưỡng thời gian tuyệt đối (kiểm bằng review, công cụ chỉ nhắc).

**Hạn chế đã biết:** `verify_content` chạy code thật nên cần môi trường đủ công cụ (g++, GPU nếu có bài CUDA). Bài cần GPU được đánh dấu `requires_gpu: true` (trường tùy chọn của `exercise.yaml`, thêm khi cần) và công cụ bỏ qua có cảnh báo khi không có GPU.

## Unit test: những ca bắt buộc

**Grading**
- `numeric`: `12`, `"12.5"`, `"12,5"`, `"1e3"`, `"3 GB"`, `"abc"` (không parse được thì sai); đúng sát biên dung sai và vượt biên.
- `multi`: chọn thiếu, chọn thừa, đúng; thứ tự không quan trọng.
- `ordering`/`matching`: bản xáo **không bao giờ** trùng thứ tự đúng; xáo ổn định giữa các lần gọi; `public_view` không chứa đáp án.
- `public_view` của **mọi** loại: không chứa `answer`, `answers`, `regex`, `pairs` (test tự động duyệt toàn bộ registry).

**Execution**
- Timeout thật sự diệt tiến trình (và tiến trình con).
- Output vượt giới hạn bị cắt.
- `safe_join` chặn `../`, đường dẫn tuyệt đối, symlink thoát ra ngoài.
- File người học không ghi đè được `tests/`.
- Bài không có test nào → fail.
- Chương trình test C++ crash (tín hiệu) hay thoát mã khác 0 sau vài dòng `[PASS]` → fail.

**Tiến độ**
- Trả lời sai rồi đúng → `passed` giữ nguyên sau khi sai lại.
- Bài xong khi đủ đọc + quiz + bài tập.
- Thêm câu hỏi mới vào bài đã xong làm bài về "đang học".
- Streak qua ngày, qua đêm giao thừa, khi hôm nay chưa học nhưng hôm qua có.

**Bảo mật**
- `Host` lạ → 403; `Origin` lạ → 403; WebSocket với `Origin` lạ bị đóng.
- `/api/` không tồn tại → 404 JSON (không rơi vào `index.html`).

## Định nghĩa "xong"

**Một bài học xong khi:**
- `verify_content` sạch.
- Mục tiêu đo được; có ≥ 3 loại câu hỏi; mỗi câu có `explanation`.
- Có ít nhất một bài tập (trừ bài thuần khái niệm, ghi rõ lý do).
- Bạn (người học đầu tiên) đã đọc thử từ đầu đến cuối trên giao diện thật và không vấp chỗ nào mơ hồ.
- Số liệu và khẳng định kỹ thuật đã được kiểm chứng (chạy thật hoặc đối chiếu nguồn).

**Một tính năng xong khi:**
- Có test (unit cho logic, tích hợp cho đường API).
- Không vi phạm quy tắc tầng.
- Tài liệu cập nhật.
- Chạy được trên container thật, không chỉ trong môi trường dev.

## Chạy tất cả

Một lệnh duy nhất gom mọi thứ (ví dụ `make check` hoặc `container/lab.sh check`):

```
ruff format --check && ruff check
mypy backend/app            # hoặc pyright
lint-imports                # import-linter: quy tắc tầng
pytest backend/tests
python -m app.tools.verify_content
npm --prefix frontend run lint && npm --prefix frontend run typecheck && npm --prefix frontend test
```
