# 03. Mô hình nội dung

Nội dung là **dữ liệu**: YAML cho cấu trúc, Markdown cho lời giảng. Backend đọc lại file ở mỗi request, nên sửa nội dung xong chỉ cần tải lại trang, không cần restart.

## Cây thư mục

```
content/
├── roadmap.yaml
└── modules/
    └── <module-id>/
        ├── module.yaml
        └── lessons/
            └── <lesson-id>/
                ├── lesson.yaml
                ├── theory.md
                ├── quiz.yaml                 (tùy chọn)
                └── exercises/
                    └── <exercise-id>/
                        ├── exercise.yaml
                        ├── starter/          file người học được sửa
                        ├── tests/            test ẩn, chỉ chép vào lúc Check
                        └── solution/         lời giải tham chiếu
```

**Quy tắc id:** chữ thường, số, `-` và `_`, bắt đầu bằng chữ hoặc số (`^[a-z0-9][a-z0-9_-]*$`). Id trùng tên thư mục. Đã đặt thì **không đổi** vì tiến độ được lưu theo id.

## `roadmap.yaml`

Mô tả 32 mục (đánh số 0-31) của lộ trình, kể cả mục chưa có bài.

```yaml
phases:
  - id: core-foundations
    title: Core Foundations
    sections:
      - id: numerical-computing        # id của section
        title: "2.6 Numerical Computing"
        tag: CORE                      # CORE | PRACTICE | OPTIONAL
        summary: Số thực, ổn định số học, softmax ổn định.
        topics: [FP32/BF16/FP16, overflow, log-sum-exp]   # hiển thị ở trang roadmap
        project: Tự viết stable softmax và online softmax.
        milestones: []
        module: numerical-computing    # trùng id thư mục module; bỏ trống nếu chưa viết
```

Mục không có `module` hiển thị là **outline** (chỉ có đề cương). Gắn `module` khi đã viết nội dung; không cần sửa gì khác.

## `module.yaml`

```yaml
id: numerical-computing
title: Numerical Computing
summary: Vì sao (a+b)+c khác a+(b+c), và hệ quả với inference.
section: numerical-computing
tag: CORE
estimated_hours: 6
prerequisites: []              # id module khác
lessons: [float-formats, stable-softmax, online-softmax]   # thứ tự học
milestones:
  - Giải thích được vì sao phép cộng float không có tính kết hợp.
  - Tự viết online softmax khớp kết quả stable softmax.
```

`lessons` quyết định thứ tự và nút Trước/Sau. Thư mục bài không nằm trong danh sách này sẽ không hiện.

## `lesson.yaml`

```yaml
id: stable-softmax
title: Softmax ổn định số
summary: Trừ max trước khi exp, log-sum-exp.
estimated_minutes: 40
objectives:
  - Giải thích overflow của exp trong softmax ngây thơ
  - Viết softmax ổn định bằng NumPy
exercises: [implement-softmax, debug-softmax]   # thứ tự bài tập
```

Câu hỏi quiz **không** liệt kê ở đây; chúng nằm trong `quiz.yaml`.

## `theory.md`

Markdown mở rộng. Ngoài cú pháp chuẩn còn có:

| Cú pháp | Ý nghĩa |
|---|---|
| `$...$`, `$$...$$` | Công thức KaTeX |
| Khối code có ngôn ngữ | Tô màu cú pháp; khối `python`/`cpp` có thể thêm nút "Chạy thử" (scratch) |
| `:::question <id>` | Chèn câu hỏi `<id>` của `quiz.yaml` **tại vị trí này** |
| `:::exercise <id>` | Chèn bài tập `<id>` tại vị trí này |
| `:::widget <name> {json}` | Chèn widget tương tác đã đăng ký, props là JSON một dòng |
| `:::note` / `:::warning` / `:::tip` ... `:::` | Khung chú ý |

Câu hỏi và bài tập **không** được nhúng bằng directive vẫn hiện, xếp ở cuối bài. Nhờ vậy nội dung không bao giờ bị mất vì quên chèn.

Ví dụ:

```markdown
## Vì sao softmax ngây thơ hỏng

$$\mathrm{softmax}(x)_i = \frac{e^{x_i}}{\sum_j e^{x_j}}$$

Với `x = [1000, 1001]`, `exp(1000)` tràn thành `inf`.

:::question overflow-why

:::widget float-explorer {"format": "fp16"}

:::exercise implement-softmax
```

## `quiz.yaml`

```yaml
questions:
  - id: overflow-why
    type: single
    prompt: Vì sao `exp(1000)` trong float32 gây lỗi?
    options: ["Tràn thành inf", "Làm tròn về 0", "Trả NaN ngay", "Không lỗi"]
    answer: 0
    explanation: float32 tối đa khoảng 3.4e38; exp(89) đã vượt.
    hint: Nhớ giới hạn biểu diễn của float32.   # tùy chọn
```

`explanation` **bắt buộc** với mọi câu hỏi; đó là nơi học thật sự diễn ra.

> **Bẫy YAML:** YAML 1.1 đọc `yes`, `no`, `on`, `off` (không có nháy) thành boolean. Lựa chọn dạng chữ như vậy phải đặt trong nháy: `options: ["yes", "no"]`. `verify_content` sẽ báo lỗi spec nếu quên.

### Các loại câu hỏi

| `type` | Trường riêng | Cách chấm |
|---|---|---|
| `single` | `options: [str]`, `answer: int` | đúng khi chọn đúng chỉ số |
| `multi` | `options: [str]`, `answer: [int]` | đúng khi chọn đúng **toàn bộ** tập |
| `numeric` | `answer: number`, `tolerance_pct` (mặc định 1), `tolerance_abs` (mặc định 0), `unit` | đúng khi sai số ≤ max(tuyệt đối, % của đáp án). Chấp nhận `12,5`, `1e3`, `3 GB` |
| `text` | `answers: [str]`, `regex` (tùy chọn) | không phân biệt hoa thường, gộp khoảng trắng |
| `code_output` | `code: str`, `answers: [str]` | so từng dòng, bỏ khoảng trắng cuối dòng |
| `ordering` | `items: [str]` viết **theo thứ tự đúng** | người học sắp lại; client nhận bản đã xáo |
| `matching` | `pairs: [{left, right}]` | người học nối; vế phải bị xáo |

Đáp án (`answer`, `answers`, `regex`, `pairs`) **không bao giờ** được gửi xuống trình duyệt trước khi trả lời; mỗi grader khai báo `private_fields` của nó.

Lưu ý với `numeric`: dung sai là giá trị **lớn hơn** trong hai loại, nên chỉ đặt `tolerance_abs` mà không đặt `tolerance_pct` thì 1% mặc định thường lấn át nó (với đáp án 1001,3, 1% là ±10). `verify_content` báo lỗi trường hợp này; muốn chỉ dùng dung sai tuyệt đối thì đặt `tolerance_pct: 0`.

Cũng với `numeric`: dấu phẩy được hiểu là **dấu thập phân** (`12,5` = 12.5), nên `1,000` bị đọc thành 1.0. Đề bài nên yêu cầu nhập số không có dấu phân cách hàng nghìn, hoặc ghi rõ đơn vị lớn hơn (GB thay vì byte).

`numeric` là loại quan trọng nhất cho tinh thần "tính trước, đo sau" của lộ trình (KV cache bao nhiêu GB, TPOT lý thuyết bao nhiêu ms).

## `exercise.yaml`

```yaml
id: implement-softmax
title: Cài đặt softmax ổn định
kind: implement            # implement | debug | benchmark
runner: python             # python | cpp | cuda (xem execution/registry)
instructions: |
  Hoàn thành `softmax(x)` trong `softmax.py`. Phải đúng với đầu vào lớn.
files: [softmax.py]        # file người học được sửa, tính từ starter/
entry: softmax.py          # file chạy khi bấm Run (mặc định: files[0])
test_entry: tests/test_softmax.py   # mặc định: tests/ (python), tests/test_main.cpp (cpp), tests/test_main.cu (cuda)
flags: []                  # cờ biên dịch thêm (cpp, cuda)
hints:
  - Trừ max trước khi gọi exp.
  - Kiểm tra tổng bằng 1 trên đầu vào [1000, 1001].
timeout_s: 20              # tùy chọn, ghi đè mặc định
requires_gpu: false        # true: verify_content bỏ qua phần chạy trên máy không có GPU (mọi bài cuda)
```

### Ba loại bài tập

| `kind` | Mục đích | Ví dụ |
|---|---|---|
| `implement` | Viết hàm theo đặc tả | Cài online softmax |
| `debug` | Sửa code có lỗi cài sẵn | Softmax hay trả NaN, tìm và sửa |
| `benchmark` | Phải đạt ngưỡng hiệu năng | Matmul blocked nhanh hơn bản ngây thơ ≥ 3x |

**Quy tắc cho `benchmark`:** ngưỡng là **tỉ lệ** so với baseline đo trong *cùng một lần chạy*, không phải mili giây tuyệt đối, vì mỗi máy một khác. Test đo cả baseline và bài làm, rồi so sánh.

**"Dự đoán rồi đo"** không phải một `kind` riêng. Nó là cặp: một câu hỏi `numeric` (ước lượng) rồi một bài `benchmark` (đo thật), đặt cạnh nhau trong cùng bài.

### Test ẩn và cách chạy

- Người học chỉ thấy `starter/`. Thư mục `tests/` **không** gửi về trình duyệt.
- Lúc **Check**, backend tạo thư mục tạm, ghi `starter/` rồi file của người học, **rồi mới ghi `tests/`** (test ghi sau cùng nên code người học không thể ghi đè hay làm giả test).
- Test đọc code người học bằng `import` thông thường (Python) hoặc `#include` (C++).

**Giao thức kết quả:**
- Python: `pytest`, đọc kết quả từ JUnit XML; mỗi test case thành một dòng pass/fail kèm thông điệp.
- C++: chương trình test in mỗi ca một dòng `[PASS] tên` hoặc `[FAIL] tên: lý do`.

## Ref và luật hoàn thành

Tiến độ lưu theo **ref**, chuỗi ổn định dựng từ id. Mọi ref được tạo trong `domain/refs.py`, không nơi nào khác ghép tay.

| Loại | Ref | Ví dụ |
|---|---|---|
| Đã đọc bài | `read:<module>/<lesson>` | `read:numerical-computing/stable-softmax` |
| Câu hỏi | `quiz:<module>/<lesson>/<question>` | `quiz:numerical-computing/stable-softmax/overflow-why` |
| Bài tập | `exercise:<module>/<lesson>/<exercise>` | `exercise:numerical-computing/stable-softmax/implement-softmax` |
| Milestone | `<module>#<index>` | `numerical-computing#0` |
| Ghi chú | `<module>/<lesson>` | `numerical-computing/stable-softmax` |

Chỉ bài được module liệt kê trong `lessons:` và bài tập được bài liệt kê trong `exercises:` mới thuộc khóa học. Thư mục có mà không được liệt kê (bản nháp) không xem được và không ghi được tiến độ (404); luật này nằm duy nhất ở `services/catalog.py`.

**Một bài hoàn thành khi:** đã đọc **và** mọi câu quiz đã từng trả lời đúng **và** mọi bài tập đã từng pass. "Đã từng" nghĩa là đúng một lần là tính, về sau làm sai không mất tiến độ.

Tiến độ module/section/phase là tổng dồn các mục của bài bên dưới. Quy tắc nằm duy nhất ở `LearningService`; muốn đổi cách tính (ví dụ không bắt buộc bài tập), chỉ sửa chỗ đó.

> **Cảnh báo khi sửa nội dung:** thêm câu hỏi hoặc bài tập vào bài đã hoàn thành sẽ làm bài đó tụt về "đang học" vì có mục mới chưa làm. Đó là hành vi mong muốn. Đổi **id** của mục đã có sẽ làm mất tiến độ của mục đó.
