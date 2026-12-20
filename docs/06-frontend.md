# 06. Frontend

React + TypeScript + Vite, build ra file tĩnh, backend phục vụ. Mục tiêu giao diện: cảm giác của một nền tảng học tập hiện đại, tối giản, tập trung vào việc đọc và làm bài.

## Công nghệ

| Việc | Thư viện gợi ý | Ghi chú |
|---|---|---|
| Build, dev server | Vite | Dev server proxy `/api` và `/api/terminal` (ws) về backend |
| Routing | React Router | Backend đã có fallback `index.html` cho route client |
| Dữ liệu từ API | TanStack Query | Cache, invalidate sau khi ghi tiến độ |
| Editor code | Monaco Editor | Python, C++, theme đồng bộ với app |
| Terminal | xterm.js + addon-fit | Nối WebSocket `/api/terminal` |
| Markdown | react-markdown + remark-math + rehype-katex + remark-directive | Directive `:::question` v.v. |
| Tô màu code | Shiki hoặc highlight tích hợp của Monaco | Chọn một, dùng nhất quán |
| Biểu đồ/widget | SVG viết tay hoặc d3 cho widget; không kéo thư viện biểu đồ nặng nếu không cần | |
| Style | CSS variables (design tokens) + CSS modules hoặc Tailwind; **chọn một** | Xem "Design system" |
| Kiểm thử | Vitest + Testing Library | E2E bằng Playwright là tùy chọn |

Phiên bản cụ thể ghim trong `package.json`; chọn bản ổn định tại thời điểm dựng.

## Cấu trúc

```
frontend/src/
├── app/
│   ├── App.tsx              # provider (query client, router)
│   ├── routes.tsx           # bảng route, lazy-load theo feature
│   └── Layout.tsx           # sidebar + thanh trên + vùng nội dung
├── features/                # MỖI THƯ MỤC TỰ CHỨA, không import chéo ruột của nhau
│   ├── dashboard/
│   ├── roadmap/
│   ├── module/
│   ├── lesson/              # trang bài: theory + embeds
│   │   ├── LessonPage.tsx
│   │   ├── markdown/        # renderer + các directive
│   │   └── embeds/          # QuestionEmbed, ExerciseEmbed, WidgetEmbed
│   ├── quiz/
│   │   ├── QuestionCard.tsx
│   │   └── questions/       # một component mỗi loại câu hỏi + registry.ts
│   ├── exercise/            # editor, bảng kết quả test, gợi ý, lời giải
│   ├── terminal/
│   ├── notes/
│   ├── widgets/             # widget tương tác + registry.ts
│   └── system/              # panel thông tin máy/GPU
└── shared/
    ├── api/                 # client fetch, kiểu dữ liệu (khớp domain/views), hooks query
    ├── ui/                  # Button, Card, Badge, ProgressRing, Tabs, Tooltip...
    ├── hooks/
    └── lib/                 # tiện ích thuần
```

**Quy tắc phụ thuộc:** `features/*` được import `shared/*`. `shared/*` không import `features/*`. Một feature muốn dùng cái của feature khác thì qua **export công khai** (`index.ts`) của feature đó, hoặc đưa phần dùng chung xuống `shared/`.

Mỗi feature có `index.ts` liệt kê những gì được phép dùng bên ngoài.

## Các trang

| Route | Nội dung |
|---|---|
| `/` | Dashboard: vòng tiến độ, streak, biểu đồ hoạt động 14 ngày, "Tiếp tục học", "Bài kế tiếp" |
| `/roadmap` | 32 mục theo phase, lọc theo tag CORE/PRACTICE/OPTIONAL và theo trạng thái; mục outline hiện mờ kèm đề cương |
| `/modules/:module` | Tổng quan module, danh sách bài, milestone có checkbox |
| `/modules/:module/lessons/:lesson` | Trang bài học |
| `/lab` | Terminal toàn trang + scratchpad Python/C++ + thông tin máy |
| `/notes` | Mọi ghi chú, nhóm theo bài |

### Trang bài học

Bố cục hai cột trên màn hình rộng:

- **Trái:** lý thuyết, cuộn được, với câu hỏi/bài tập/widget nhúng đúng vị trí.
- **Phải:** khung thực hành "dính" (sticky). Khi người học bấm vào một bài tập thì editor + kết quả hiện ở đây, lý thuyết vẫn đọc được bên cạnh. Trên màn hẹp, khung thực hành chuyển xuống dưới hoặc thành ngăn kéo.

Chi tiết hành vi:
- Cuộn tới cuối lý thuyết thì tự gọi `POST .../read` (hoặc có nút "Đánh dấu đã đọc").
- Thanh tiến độ của bài ở đầu trang: đã đọc, số câu đúng, số bài tập pass.
- Nút Trước/Sau theo `prev`/`next`.
- Ghi chú ở ngăn kéo bên cạnh, tự lưu sau khi ngừng gõ (debounce ~800 ms).

### Khối bài tập

- Tabs theo file nếu bài có nhiều file (`files`).
- **Run** (chạy nhanh, xem stdout/stderr) và **Check** (chạy test ẩn, hiện danh sách test pass/fail, lỗi biên dịch nếu có).
- Gợi ý mở từng cái một (`hints/{index}`); lời giải chỉ cho xem khi người học xác nhận. Xem lời giải không tự động đánh dấu pass.
- Nháp code lưu trong `localStorage` theo ref bài tập để không mất khi tải lại; có nút "Đặt lại về starter".
- Phím tắt: `Ctrl+Enter` = Run, `Ctrl+Shift+Enter` = Check.

## Registry

Frontend có hai registry, tương ứng hai điểm mở rộng:

```ts
// features/quiz/questions/registry.ts
export const questionComponents: Record<string, QuestionComponent> = {
  single: SingleChoice,
  multi: MultiChoice,
  numeric: NumericInput,
  text: TextInput,
  code_output: CodeOutput,
  ordering: Ordering,
  matching: Matching,
};

// features/widgets/registry.ts
export const widgets: Record<string, WidgetComponent<any>> = {
  "float-explorer": FloatExplorer,
  "attention-matrix": AttentionMatrix,
  "kv-cache-calculator": KVCacheCalculator,
  "roofline": Roofline,
};
```

Giao diện của một component câu hỏi:

```ts
type QuestionProps = {
  spec: QuestionSpec;                       // từ API, đã bỏ đáp án
  onSubmit(answer: unknown): Promise<AnswerResult>;
  disabled: boolean;
};
```

Component chỉ lo **nhập** đáp án và **hiển thị** `reveal`; chấm điểm luôn ở backend. Loại `type` lạ thì hiện khung báo "loại câu hỏi chưa hỗ trợ" thay vì làm hỏng cả trang.

Giao diện widget: nhận `props` từ directive (JSON), tự chứa state, **không gọi API** (widget là minh họa thuần, chạy được offline và test được độc lập).

## Widget tương tác dự kiến

| Widget | Mục đích | Module dùng |
|---|---|---|
| `float-explorer` | Chỉnh bit của FP16/BF16/FP32, thấy giá trị, làm tròn, tràn | numerical-computing |
| `softmax-playground` | Kéo logits, so sánh softmax ngây thơ vs ổn định | numerical-computing |
| `attention-matrix` | Q, K, V nhỏ; hiển thị ma trận điểm, mask causal, softmax | attention-kv-cache |
| `kv-cache-calculator` | Nhập layer, head, dtype, độ dài, batch; so MHA/GQA/MLA | attention-kv-cache |
| `cache-growth` | Hoạt họa cache lớn dần theo token khi decode | attention-kv-cache |
| `roofline` | Vẽ mô hình roofline, đặt phép toán lên đồ thị | perf-modeling |
| `matmul-tiling` | Hoạt họa duyệt ma trận theo hàng, theo block, cache hit/miss | perf-modeling |

## Design system

- **Theme tối là mặc định**, hỗ trợ sáng; màu định nghĩa bằng CSS variables (`--bg`, `--surface`, `--text`, `--muted`, `--accent`, `--ok`, `--warn`, `--err`...), không hard-code màu trong component.
- Tag CORE/PRACTICE/OPTIONAL có màu riêng, dùng nhất quán ở roadmap, module, bài.
- Trạng thái (`outline`, `not_started`, `in_progress`, `done`) có biểu tượng + màu, **không** chỉ dựa vào màu (hỗ trợ người mù màu).
- Font: một font sans cho UI, một font mono cho code; kích thước đọc lý thuyết thoải mái (cỡ 16-18px, dòng không quá ~75 ký tự).
- Khoảng cách theo thang (4/8/12/16/24/32px); bo góc và đổ bóng dùng token, không số tùy hứng.
- Chuyển động ngắn, tôn trọng `prefers-reduced-motion`.
- Mọi điều khiển dùng được bằng bàn phím, có focus rõ ràng; tương phản đạt WCAG AA.

## Quy ước dữ liệu

- Kiểu TypeScript ở `shared/api/types.ts` **phản chiếu** `domain/views.py`. Khi sửa DTO backend, sửa cặp này cùng một commit. (Có thể sinh tự động từ `openapi.json`, xem [12](12-build-plan.md).)
- Sau mỗi thao tác ghi tiến độ (`answer`, `check`, `read`, milestone), invalidate các query: `lesson`, `module`, `roadmap`, `dashboard`.
- Không lưu trạng thái server (tiến độ, ghi chú) trong state cục bộ lâu dài; nguồn sự thật là API.
