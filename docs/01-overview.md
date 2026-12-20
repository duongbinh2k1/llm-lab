# 01. Tổng quan

## Mục tiêu

Một trang học tập kiểu hiện đại (tham khảo cảm giác của Brilliant, Exercism, các notebook của Karpathy), nơi mỗi bài có **lý thuyết và thực hành ngay cạnh nhau**. Người dùng đầu tiên và duy nhất ở giai đoạn này là chính tác giả, chạy trên máy cá nhân.

## Phạm vi

**Làm:**
- Theo dõi lộ trình 32 mục, hiển thị tiến độ theo phase, mục, module, bài.
- Bài học dạng Markdown có công thức, code, quiz và bài tập xen kẽ.
- Quiz đa dạng loại câu hỏi, chấm tự động.
- Bài tập code (Python, C++) có editor trong web, nút Run và Check, test ẩn tự chấm.
- Terminal thật trong trình duyệt, nối vào container lab.
- Ghi chú theo bài, milestone, streak, thống kê hoạt động.
- Widget tương tác giải thích khái niệm (attention, KV cache, roofline...).

**Không làm (chủ ý):**
- Đăng nhập, nhiều người dùng, phân quyền. Chỉ chạy local, chỉ nhận kết nối từ localhost.
- Deploy lên internet.
- Sandbox đủ mạnh để chạy code của người lạ. Ranh giới an toàn là container, và người chạy là chính chủ.
- Tự sinh nội dung bằng LLM lúc chạy. Nội dung được viết và duyệt trước.

## Các quyết định đã chốt

| Chủ đề | Quyết định |
|---|---|
| Máy chạy | Windows + WSL2, GPU NVIDIA |
| Container | Podman (rootless), GPU qua CDI |
| Cách thực hành | Editor trong web, gửi code vào lab để chạy, test tự chấm |
| Backend | Python 3.12+, FastAPI, SQLite |
| Frontend | React + TypeScript + Vite, build tĩnh, backend phục vụ luôn |
| Nội dung | File YAML + Markdown trong `content/`, tách khỏi code |
| Phạm vi bản đầu | Khung đủ 32 mục trong roadmap, 3 module viết kỹ |
| Tính năng bản đầu | Tiến độ + milestone, tự chấm, ghi chú, widget tương tác |

## Người dùng và kịch bản chính

1. Mở dashboard: thấy tiến độ tổng, streak, bài đang dở, bài tiếp theo.
2. Vào bài: đọc lý thuyết, gặp câu hỏi giữa bài, trả lời, nhận giải thích.
3. Làm bài tập: sửa code trong editor, **Run** để thử, **Check** để chạy test ẩn, xem từng test pass hay fail, xin gợi ý, cuối cùng xem lời giải.
4. Mở terminal để thử nghiệm tự do (`nvidia-smi`, `python`, `g++`, profiler).
5. Viết ghi chú, tick milestone, đánh dấu đã đọc.

## Thuật ngữ

| Từ | Nghĩa |
|---|---|
| Phase | Nhóm lớn của roadmap (Core Foundations, Deep Learning, ...) |
| Section | Một mục đánh số trong roadmap (ví dụ "8. Transformer Architecture") |
| Module | Đơn vị nội dung có thể học được, thường ứng với một section |
| Lesson | Một bài trong module: lý thuyết + quiz + bài tập |
| Question | Một câu hỏi quiz |
| Exercise | Một bài tập code |
| Lab | Container Podman chứa toàn bộ môi trường chạy code |
| Ref | Chuỗi định danh ổn định dùng để lưu tiến độ (xem 03) |
