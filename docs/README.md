# LLM Systems Lab: bộ tài liệu thiết kế

Nền tảng học tập chạy local, kết hợp lý thuyết và thực hành, bám theo lộ trình *Data Science, AI và LLM Systems Engineering* (32 mục, đánh số 0-31). Phần code nặng (PyTorch, C++, CUDA, benchmark) chạy trong một container Podman gọi là **lab**; trình duyệt chỉ là giao diện.

## Đọc theo thứ tự nào

| # | Tài liệu | Trả lời câu hỏi |
|---|---|---|
| 01 | [Tổng quan](01-overview.md) | Làm gì, cho ai, không làm gì, các quyết định chốt |
| 02 | [Kiến trúc](02-architecture.md) | Các tầng, quy tắc phụ thuộc, luồng request, cấu trúc thư mục |
| 03 | [Mô hình nội dung](03-content-model.md) | Định dạng file bài học, quiz, bài tập; id và ref; luật hoàn thành |
| 04 | [API](04-api.md) | Danh sách endpoint, lỗi, WebSocket terminal |
| 05 | [Thực thi code & bảo mật](05-execution-security.md) | Chạy code người học thế nào, chấm bài, ranh giới an toàn |
| 06 | [Frontend](06-frontend.md) | Cấu trúc theo feature, registry, trang bài học, design system |
| 07 | [Môi trường lab](07-lab-environment.md) | Podman trên WSL2 + GPU NVIDIA, Containerfile, volume |
| 08 | [Convention](08-conventions.md) | Đặt tên, style code, commit, viết nội dung |
| 09 | [Hướng dẫn mở rộng](09-extension-guide.md) | Thêm bài, module, loại câu hỏi, ngôn ngữ, widget, tính năng |
| 10 | [Kiểm thử & chất lượng](10-testing-quality.md) | `verify_content`, test, định nghĩa "xong" |
| 11 | [Kế hoạch nội dung](11-content-plan.md) | Ánh xạ 32 mục sang module; 3 module đầu viết kỹ |
| 12 | [Kế hoạch xây dựng](12-build-plan.md) | Thứ tự làm, tiêu chí nghiệm thu từng chặng |
| - | [ADR](adr/0001-decisions.md) | Lý do của các quyết định kiến trúc |

## Trạng thái hiện tại

- **Backend (chặng B0) và bài mẫu `stable-softmax` (chặng B1) đã có**, có test; xem [12](12-build-plan.md). Chưa có frontend, Containerfile; terminal WebSocket chưa cài đặt.
- `content/roadmap.yaml` là khung tạm, cần điền chi tiết từ file lộ trình gốc.

## Ba nguyên tắc xuyên suốt

1. **Nội dung là dữ liệu, không phải code.** Thêm bài = thêm thư mục, không sửa code.
2. **Mở rộng bằng registry, không bằng `if/else`.** Loại câu hỏi, ngôn ngữ chạy code, widget đều đăng ký vào registry.
3. **Mỗi tầng chỉ biết tầng ngay dưới nó.** Router không biết SQL, service không biết HTTP, domain không biết gì cả.
