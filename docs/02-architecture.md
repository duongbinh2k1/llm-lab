# 02. Kiến trúc

## Bức tranh tổng thể

```
 Trình duyệt (Windows)                     Container "lab" (Podman, trong WSL2)
┌──────────────────────┐   127.0.0.1:8000  ┌────────────────────────────────────────┐
│ React SPA            │ <───────────────> │ FastAPI                                │
│  - trang bài học     │   HTTP + WS       │  api → services → content / storage /  │
│  - Monaco editor     │                   │                   execution / grading  │
│  - xterm.js terminal │                   │ Python, g++, CUDA, PyTorch, Triton     │
└──────────────────────┘                   │ GPU qua CDI                            │
                                           └───────┬───────────┬───────────┬────────┘
                                                   │           │           │
                                              content/       data/      workspace/
                                            (bind mount)  (SQLite)    (file người học)
```

Một process backend phục vụ cả API lẫn file tĩnh của frontend đã build. Không có service thứ hai.

## Các tầng và quy tắc phụ thuộc

```
api  ──►  services  ──►  content   (đọc file nội dung)
  │           │      ──►  storage   (SQLite)
  │           │      ──►  execution (chạy code, terminal)
  │           │      ──►  grading   (chấm quiz)
  └───────────┴──────►  domain      (model dữ liệu thuần, không I/O)
```

| Tầng | Trách nhiệm | Được import | Cấm import |
|---|---|---|---|
| `domain` | Model dữ liệu, lỗi, ref, view DTO | chỉ thư viện chuẩn + pydantic | mọi tầng khác |
| `content` | Đọc cây `content/` thành model domain | `domain` | `services`, `api`, `storage` |
| `storage` | SQL, schema, migration | `domain` | `services`, `api` |
| `grading` | Chấm quiz theo loại câu hỏi | `domain` | `services`, `api`, `storage` |
| `execution` | Chạy tiến trình, terminal, workspace tạm | `domain` | `services`, `api`, `storage` |
| `services` | Use case: ghép nội dung + tiến độ + chấm + chạy | mọi tầng hạ tầng và `domain` | `api` |
| `api` | Router mỏng: parse request, gọi service, trả response | `services`, `domain` | `content`, `storage`, `execution`, `grading` |
| `container.py` | **Điểm lắp ráp duy nhất**: tạo và nối các lớp cụ thể | tất cả | - |

Ba quy tắc tầng được ép tự động bằng import-linter (`pyproject.toml`): hợp đồng `layers`, router không import hạ tầng, và chỉ composition root được biết `settings`/`container`. Router lấy service qua `app.state.services` (một `Services` bundle), không import `container.py`.

Hai hệ quả cần nhớ:
- **Router không chứa logic.** Một handler dài hơn vài dòng là dấu hiệu logic đang rò vào sai tầng.
- **Service nhận collaborator qua constructor.** Không có import cứng của lớp cụ thể trong service; test thay thế bằng bản giả dễ dàng.

## Cấu trúc thư mục

```
llm-lab/
├── backend/
│   ├── app/
│   │   ├── main.py              # app factory, middleware, mount frontend
│   │   ├── container.py         # composition root
│   │   ├── settings.py          # mọi đường dẫn và tham số, đọc từ env
│   │   ├── api/
│   │   │   ├── deps.py          # dependency: lấy service từ container
│   │   │   ├── schemas.py       # request body
│   │   │   ├── security.py      # middleware chỉ nhận localhost
│   │   │   └── routers/         # learning, practice, journal, system
│   │   ├── domain/              # content.py, views.py, refs.py, errors.py, execution.py, clock.py
│   │   ├── content/             # repository.py
│   │   ├── storage/             # db.py (schema), repositories.py
│   │   ├── grading/quiz/        # base.py, registry.py, một file mỗi nhóm loại câu hỏi
│   │   ├── execution/           # base.py, registry.py, runner mỗi ngôn ngữ, terminal.py
│   │   ├── services/            # learning, quiz, exercises, journal, system; catalog.py (chỉ mục được liệt kê); bundle.py gom các service cho api
│   │   └── tools/               # verify_content (CLI) + verifier.py; nằm ngoài các tầng, như container.py
│   └── tests/
├── content/                     # TOÀN BỘ nội dung học (dữ liệu, xem 03)
│   ├── roadmap.yaml
│   └── modules/<module>/...
├── frontend/
│   └── src/
│       ├── app/                 # router, layout, provider
│       ├── features/            # mỗi tính năng một thư mục tự chứa
│       └── shared/              # ui, api client, hooks, lib dùng chung
├── container/                   # Containerfile, script khởi chạy
├── docs/                        # tài liệu này
├── data/                        # SQLite (không commit)
└── workspace/                   # thư mục làm việc của terminal và lần chạy (không commit)
```

## Luồng request tiêu biểu

**Chấm bài tập (`POST .../exercises/{id}/check`)**

```
Router            nhận {files}, gọi ExerciseService.check
ExerciseService   1. ContentRepository.exercise() → starter + tests ẩn
                  2. gộp file người học (chỉ file được phép sửa) lên starter
                  3. workspace() tạo thư mục tạm, ghi starter+người học, rồi ghi tests SAU CÙNG
                  4. RunnerRegistry.get(runner).test() → CheckReport
                  5. ProgressRepository.record_attempt(ref, "exercise", passed)
Router            trả CheckResult {passed, report, attempts}
```

**Trả lời câu hỏi (`POST .../questions/{id}/answer`)**

```
Router      → QuizService.grade
QuizService → ContentRepository.questions() tìm câu hỏi
            → GraderRegistry.get(question.type).grade() → Outcome
            → ProgressRepository.record_attempt(ref, "quiz", correct)
```

**Mở trang bài (`GET .../lessons/{id}`)**: `LearningService.lesson` ghép nội dung + tiến độ; với mỗi câu hỏi gọi `grader.public_view()` để **bỏ đáp án** trước khi gửi về trình duyệt.

## Các điểm mở rộng (extension points)

| Muốn thêm | Điểm mở rộng | Sửa gì |
|---|---|---|
| Bài, module, mục roadmap | Cây `content/` | chỉ thêm file dữ liệu |
| Loại câu hỏi | `grading/quiz/` + `features/quiz/questions/` | 1 grader + 1 component, đăng ký vào 2 registry |
| Ngôn ngữ chạy code | `execution/` | 1 runner, đăng ký vào registry |
| Widget tương tác | `features/widgets/` | 1 component, đăng ký vào registry widget |
| Tính năng mới (flashcard, ôn tập...) | service + router + feature frontend | thêm mới, không sửa cái cũ |
| Bảng dữ liệu mới | `storage/db.py` | thêm 1 migration cuối danh sách |

Chi tiết từng bước ở [09](09-extension-guide.md).

## Cấu hình

Mọi cấu hình đi qua `settings.py`, đọc từ biến môi trường `LAB_*`:

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `LAB_CONTENT_DIR` | `<repo>/content` | Nơi chứa nội dung |
| `LAB_DATA_DIR` | `<repo>/data` | Nơi lưu SQLite |
| `LAB_WORKSPACE_DIR` | `<repo>/workspace` | Thư mục làm việc, nơi terminal mở ra |
| `LAB_FRONTEND_DIST` | `<repo>/frontend/dist` | Bản build frontend |
| `LAB_RUN_TIMEOUT_S` | `20` | Giới hạn thời gian một lần chạy |
| `LAB_MAX_CONCURRENT_RUNS` | `2` | Số lần chạy code đồng thời tối đa |
| `LAB_SHELL` | `/bin/bash` | Shell mà terminal ở trang Lab chạy |
| `LAB_MAX_TERMINALS` | `4` | Số terminal mở cùng lúc tối đa |
| `LAB_ALLOWED_ORIGINS` | (rỗng) | Origin trình duyệt được phép thêm, phân cách bằng dấu phẩy (Vite dev server) |

Không module nào được tự ghép đường dẫn hay đọc `os.environ`; chỉ `settings.py` làm việc đó.
