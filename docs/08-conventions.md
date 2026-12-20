# 08. Convention

Mục tiêu: người đọc code/nội dung sau ba tháng (kể cả chính bạn) đoán được mọi thứ nằm ở đâu và tên là gì.

## Chung

- **Ngôn ngữ:** nội dung học bằng **tiếng Việt**, giữ nguyên **thuật ngữ kỹ thuật tiếng Anh** (KV cache, softmax, kernel...). Code, tên biến, tên file, commit, comment bằng **tiếng Anh**.
- **Đặt tên thư mục/file nội dung:** `kebab-case`, chữ thường, không dấu.
- **Một khái niệm, một tên** xuyên suốt: đã gọi là `lesson` thì không chỗ nào gọi `chapter` hay `unit`.
- Không comment giải thích *cái gì* (code đã nói); chỉ comment *vì sao* khi không hiển nhiên.
- Không để code chết, TODO không có người chịu trách nhiệm, hay file `utils.py` tạp nham. Thứ dùng chung có nhà riêng (`shared/lib`, `domain/refs.py`...).

## Python (backend)

| Hạng mục | Quy ước |
|---|---|
| Phiên bản | Python 3.12+ |
| Format/lint | `ruff format` + `ruff check` (cấu hình trong `pyproject.toml`), độ dài dòng 120 |
| Kiểu | Type hint đầy đủ cho hàm công khai; `from __future__ import annotations` ở đầu mỗi module; kiểm bằng `mypy` hoặc `pyright` ở chế độ nghiêm dần |
| Model dữ liệu | `pydantic.BaseModel` cho dữ liệu qua ranh giới (file, API); `dataclass` cho giá trị nội bộ nhỏ |
| Đặt tên | module/hàm/biến `snake_case`; lớp `PascalCase`; hằng `UPPER_SNAKE`; tên riêng tư bắt đầu `_` |
| Import | tuyệt đối từ `app.` (không import tương đối giữa các tầng); thứ tự chuẩn → bên thứ ba → nội bộ |
| Hậu tố lớp | `*Repository` (truy cập dữ liệu), `*Service` (use case), `*Grader`, `*Runner`, `*Registry` |
| I/O | Chỉ ở `content/`, `storage/`, `execution/`; `domain/` và `grading/` thuần |
| Lỗi | Ném lỗi domain (`NotFound`, `InvalidInput`, `LabError`); không ném `HTTPException` ngoài tầng `api`; không `except Exception` nuốt lỗi |
| Cấu hình | Chỉ qua `Settings`; cấm `os.environ` rải rác |
| SQL | Chỉ ở `storage/repositories.py`; luôn dùng tham số hóa (`?`), không nối chuỗi |
| Khởi tạo | Chỉ `container.py` gọi constructor của lớp hạ tầng cụ thể |

### Quy tắc tầng (tóm tắt, chi tiết ở [02](02-architecture.md))

`api → services → {content, storage, execution, grading} → domain`. Đi ngược hoặc đi ngang giữa các tầng hạ tầng là sai. Có thể bảo vệ bằng `import-linter` (hợp đồng "layers") trong CI.

## TypeScript (frontend)

| Hạng mục | Quy ước |
|---|---|
| Cấu hình | `strict: true`; không `any` (dùng `unknown` rồi thu hẹp) |
| Format/lint | Prettier + ESLint (kèm `react-hooks`, `jsx-a11y`) |
| Đặt tên | component `PascalCase.tsx`; hook `useThing.ts`; hàm/biến `camelCase`; hằng `UPPER_SNAKE`; kiểu `PascalCase` |
| Component | Hàm, một component chính mỗi file; props khai báo bằng `type`; không logic gọi API trong component hiển thị thuần |
| Dữ liệu server | Chỉ qua hook ở `shared/api` (TanStack Query); không `fetch` rải rác trong component |
| Style | Chỉ dùng design token; không màu/khoảng cách số tùy hứng |
| Import | Qua `index.ts` của feature; không import vào ruột feature khác |
| Truy cập | Mọi điều khiển có nhãn và dùng được bằng bàn phím |

## API

- Tên trường JSON `snake_case`, khớp tên trường DTO Python.
- Sửa DTO backend → sửa kiểu TS tương ứng **cùng commit**.
- Thay đổi phá vỡ hợp đồng (đổi tên trường, đổi ý nghĩa) ghi vào [ADR](adr/0001-decisions.md) hoặc changelog.

## Dữ liệu và migration

- Schema SQLite chỉ **thêm** migration vào cuối danh sách `MIGRATIONS`; không sửa statement cũ.
- Đổi cách lưu = migration mới có bước chuyển dữ liệu, không xóa dữ liệu người học.
- **Id nội dung là bất biến** sau khi đã có người học (xem cảnh báo ở [03](03-content-model.md)). Muốn đổi tên hiển thị thì đổi `title`, không đổi `id`.

## Viết nội dung học

Cấu trúc một bài tốt:

1. **Mục tiêu** (3-4 gạch đầu dòng, đo được: "giải thích được...", "viết được...").
2. **Trực giác** trước, công thức sau; ví dụ số nhỏ tính tay được.
3. **Câu hỏi xen kẽ** ngay sau mỗi ý chính (đừng dồn hết xuống cuối).
4. **Bài tập** áp dụng ngay điều vừa học.
5. **Tóm tắt** và liên kết sang bài/khái niệm liên quan.

Quy tắc:
- Mỗi câu hỏi **phải có `explanation`**, giải thích *vì sao* đúng và nói rõ lỗi hay gặp của đáp án sai.
- Trộn **ít nhất 3 loại** câu hỏi mỗi bài; không toàn trắc nghiệm.
- Câu `numeric` luôn ghi rõ **đơn vị** trong đề và `unit`; nêu cách làm tròn nếu cần.
- Câu trắc nghiệm: các đáp án sai **hợp lý và độ dài tương đương**, không để đáp án đúng luôn dài nhất.
- Bài tập có **starter chạy được** (không crash) nhưng **fail test**; lời giải trong `solution/` **pass** toàn bộ test.
- Lỗi của bài `debug` phải thuộc loại **có thật** gặp trong thực tế (tràn số, quên `synchronize`, off-by-one ở mask), không phải lỗi cú pháp ngớ ngẩn.
- Thông báo của test phải **hướng dẫn được**: nói đầu vào nào sai, kỳ vọng gì, nhận được gì.
- Số liệu cụ thể (kích thước model, băng thông GPU) ghi nguồn hoặc ghi rõ là ví dụ; con số phần cứng đổi theo thời gian.
- Không sao chép nguyên văn đoạn dài từ sách/bài báo; diễn đạt lại và dẫn nguồn.

## Git

- Commit theo **Conventional Commits**: `feat(content): add stable-softmax lesson`, `fix(grading): tolerate comma decimals`, `docs: ...`, `refactor(services): ...`, `test: ...`, `chore: ...`.
- Scope gợi ý: `content`, `api`, `services`, `grading`, `execution`, `storage`, `frontend`, `container`, `docs`.
- Một commit một ý; thay đổi nội dung tách khỏi thay đổi code khi có thể.
- Nhánh: `main` luôn chạy được; làm việc trên nhánh `feat/...`, `content/...`.
- Không commit: `data/`, `workspace/`, `frontend/dist/`, `node_modules/`, `.venv/`, `__pycache__/`.
