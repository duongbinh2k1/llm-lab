# 09. Hướng dẫn mở rộng

Mỗi mục bên dưới là một **công thức**: liệt kê chính xác file cần động tới và file **không** được động tới. Nếu một việc đòi sửa nhiều hơn danh sách, thiết kế đang bị phá; dừng lại và xem [02](02-architecture.md).

## 1. Thêm một bài học vào module có sẵn

Chỉ thêm dữ liệu.

1. Tạo `content/modules/<module>/lessons/<lesson>/` với `lesson.yaml` và `theory.md`.
2. (Tùy chọn) `quiz.yaml`; mỗi bài tập một thư mục `exercises/<id>/` đủ `exercise.yaml`, `starter/`, `tests/`, `solution/`.
3. Thêm `<lesson>` vào `lessons:` của `module.yaml` (đúng vị trí học).
4. Chạy `python -m app.tools.verify_content` (xem [10](10-testing-quality.md)).

Không sửa: bất kỳ file code nào.

## 2. Thêm một module mới

1. Tạo `content/modules/<module>/module.yaml` và các bài (mục 1).
2. Trong `content/roadmap.yaml`, tìm section tương ứng và gán `module: <module>`. Nếu section chưa có, thêm vào đúng phase.
3. `verify_content`.

Không sửa: code. Roadmap tự chuyển section từ "outline" sang có nội dung và tính tiến độ.

## 3. Thêm một mục vào roadmap (chưa có nội dung)

Thêm một block `section` vào `roadmap.yaml` (có `topics`, `project`, `milestones` để làm đề cương). Không gán `module`. Mục này hiện là outline.

## 4. Thêm một loại câu hỏi

Ví dụ: loại `fill_code` (điền chỗ trống trong đoạn code).

**Backend**
1. Tạo grader trong `backend/app/grading/quiz/`: lớp con của `QuestionGrader` với `type = "fill_code"`, cài `grade()`; ghi đè `public_view()` nếu cần xáo/ẩn dữ liệu; khai báo `private_fields` cho mọi trường chứa đáp án; cài `validate()` để báo lỗi cho tác giả nội dung.
2. Đăng ký trong `default_registry()` của `grading/quiz/registry.py` (một dòng).
3. Thêm test cho grader (xem [10](10-testing-quality.md)).

**Frontend**
4. Tạo component trong `features/quiz/questions/` theo giao diện `QuestionProps`.
5. Thêm vào `questionComponents` ở `features/quiz/questions/registry.ts` (một dòng).

**Tài liệu**
6. Thêm một dòng vào bảng loại câu hỏi ở [03](03-content-model.md) và hình dạng `answer` ở [04](04-api.md).

Không sửa: service, router, repository, trang bài học, schema SQLite.

## 5. Thêm một ngôn ngữ chạy code

Mẫu có sẵn: `cuda` (biên dịch bằng `nvcc`).

1. Tạo `execution/<tên>_runner.py`. Ngôn ngữ biên dịch rồi chạy: lớp con của `CompiledRunner`, chỉ khai báo `name`, cờ, file test mặc định và timeout biên dịch (xem `cuda_runner.py`). Ngôn ngữ khác: lớp có `name`, `run()` và `test()` trả `ProcessResult`/`CheckReport` (xem hợp đồng ở [05](05-execution-security.md)), tái dùng `run_process`.
2. Đăng ký trong `default_registry()` của `execution/registry.py` (một dòng). Nếu runner cần đường dẫn công cụ (ví dụ `nvcc`), thêm tham số cho `default_registry`, một trường trong `Settings` và truyền nó ở `container.py`.
3. Nếu cần chạy "scratch" cho ngôn ngữ đó, thêm tên file mặc định vào `_SCRATCH_FILES` của `services/exercises.py`.
4. Bài tập dùng bằng `runner: <tên>` trong `exercise.yaml`; bài cần GPU thêm `requires_gpu: true`.
5. Đảm bảo công cụ có trong image ([07](07-lab-environment.md)) và `/api/system` báo phiên bản của nó nếu hữu ích.
6. Test runner (một chương trình nhỏ biên dịch và chạy được, một chương trình lỗi biên dịch cho ra `build_error`).

Không sửa: router, service ngoài một dòng ở bước 3, frontend (editor dùng `runner` để chọn ngôn ngữ tô màu; thêm ánh xạ ở `features/exercise` nếu cần).

## 6. Thêm một widget tương tác

1. Tạo component trong `frontend/src/features/widgets/<tên>/` (tên thư mục **là** tên widget), nhận `WidgetProps` từ `contract.ts`, tự kiểm tra props JSON, không gọi API. Control lấy từ `shared/ui` (`Slider`, `ToggleButton`, `SegmentedControl`...).
2. Đăng ký trong `features/widgets/registry.ts`.
3. Dùng trong `theory.md` bằng `:::widget <tên> {"...": ...}`.
4. Ghi widget vào bảng ở [06](06-frontend.md).

Không sửa: backend, hệ thống markdown, trang bài học.

## 7. Thêm một loại bài tập (`kind`)

`kind` hiện chỉ để **gắn nhãn** hiển thị; cách chấm không đổi theo `kind`. Thêm giá trị mới vào `ExerciseKind` trong `domain/content.py`, kiểu TS tương ứng, và biểu tượng/nhãn ở frontend. Nếu loại mới cần cách chấm khác (ví dụ chấm bằng so khớp output thay vì test), đó là một **runner** mới, không phải `kind` mới (mục 5).

## 8. Thêm một tính năng mới (ví dụ: ôn tập lặp lại ngắt quãng)

Làm theo thứ tự, mỗi bước là một commit:

1. **Domain:** thêm model/DTO ở `domain/` (và ref mới ở `refs.py` nếu cần định danh).
2. **Storage:** thêm migration **mới** ở cuối `MIGRATIONS`, thêm repository trong `storage/repositories.py` (hoặc file mới nếu lớn).
3. **Service:** lớp mới (ví dụ `services/review.py`) nhận repository qua constructor.
4. **Container:** tạo và đưa vào `Container` (`container.py`), thêm hàm dependency ở `api/deps.py`.
5. **API:** router mới `api/routers/review.py`, đăng ký ở `main.py`.
6. **Frontend:** thư mục `features/review/` tự chứa (trang, component, hook); thêm route ở `app/routes.tsx` và mục ở sidebar.
7. **Tài liệu:** cập nhật [04](04-api.md) và, nếu có bảng mới, [03](03-content-model.md).

Không sửa: logic của các service hiện có. Nếu tính năng mới cần *đọc* tiến độ, nó gọi repository/service hiện có, không đào vào bảng của người khác.

## 9. Đổi cách tính tiến độ

Chỉ sửa `services/learning.py` (`_item_refs`, `_LessonEntry`). Ví dụ: không bắt buộc bài tập `kind: benchmark`; chỉ cần lọc chúng khỏi `_item_refs`. Không sửa DB.

## 10. Đổi công nghệ lưu trữ

Mọi SQL nằm trong `storage/`. Đổi sang cơ sở dữ liệu khác = viết lại `storage/` giữ nguyên chữ ký của `ProgressRepository`, `NotesRepository`, `MilestoneRepository`. Service không đổi.

## Danh sách kiểm tra trước khi merge

- [ ] Chạy `verify_content` sạch.
- [ ] Chạy test backend và frontend sạch.
- [ ] Không có import vi phạm quy tắc tầng.
- [ ] Doc liên quan đã cập nhật.
- [ ] Không đổi id nội dung đã tồn tại (trừ khi chấp nhận mất tiến độ mục đó).
