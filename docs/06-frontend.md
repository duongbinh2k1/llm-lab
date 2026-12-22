# 06. Frontend

React + TypeScript + Vite, build ra file tĩnh, backend phục vụ. Mục tiêu giao diện: cảm giác của một nền tảng học tập hiện đại, tối giản, tập trung vào việc đọc và làm bài.

## Công nghệ

| Việc | Thư viện gợi ý | Ghi chú |
|---|---|---|
| Build, dev server | Vite | Dev server proxy `/api` và `/api/terminal` (ws) về backend |
| Routing | React Router | Backend đã có fallback `index.html` cho route client |
| Dữ liệu từ API | TanStack Query | Cache, invalidate sau khi ghi tiến độ |
| Editor code | Monaco Editor, đóng gói cục bộ | Chỉ grammar Python, C++ và shell, chọn theo đuôi của từng file (`editorLanguage`): một bài tập runner python có thể có file `.sh`; tải khi mở bài tập đầu tiên, không qua CDN |
| Terminal | `@xterm/xterm` + `@xterm/addon-fit` | Nối WebSocket `/api/terminal`; màu lấy từ token `--ansi-*` |
| Markdown | react-markdown + remark-gfm + remark-math + rehype-katex | Directive tách trước khi render (`features/lesson/theory.ts`), cùng luật với `backend/app/content/directives.py`. Không có `rehype-raw`: HTML thô hiện thành chữ |
| Tô màu code | Shiki cho code tĩnh, Monaco cho editor | Cả hai lấy màu từ cùng bộ token `--syntax-*` (ADR-014); grammar Shiki tải theo từng ngôn ngữ khi cần |
| Biểu đồ/widget | SVG viết tay hoặc d3 cho widget; không kéo thư viện biểu đồ nặng nếu không cần | |
| Style | CSS variables (design tokens) + CSS Modules | Đã chọn, không dùng Tailwind. Xem "Design system" |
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
│   ├── lesson/              # trang bài: tách directive (theory.ts), TheoryView, khung thực hành, đánh dấu đã đọc
│   ├── quiz/
│   │   ├── QuestionCard.tsx
│   │   └── questions/       # một body mỗi loại câu hỏi + registry.ts
│   ├── exercise/            # Monaco (monacoSetup.ts), nháp, Run/Check, kết quả test, gợi ý, lời giải
│   ├── terminal/            # xterm.js + WebSocket (protocol.ts, useTerminalSession.ts)
│   ├── scratch/             # scratchpad Python/C++, dùng CodeEditor của exercise
│   ├── lab/                 # trang /lab: ghép terminal, scratch, system
│   ├── notes/
│   ├── widgets/             # widget tương tác + registry.ts
│   └── system/              # panel thông tin máy/GPU
└── shared/
    ├── api/                 # client fetch, kiểu dữ liệu (khớp domain/views), hooks query
    ├── ui/                  # tokens.css và MỌI control: Button, IconButton, Checkbox, ChoiceGroup, Select, Slider, TextInput, TextArea, Tabs, ToggleButton, ReorderList...
    ├── markdown/            # Markdown (prose / compact / inline), CodeBlock, tô màu Shiki
    ├── hooks/
    └── lib/                 # tiện ích thuần: routes, tokens (đọc token màu), platform (phím tắt theo hệ điều hành), storage (localStorage)
```

**Quy tắc phụ thuộc:** `features/*` được import `shared/*`. `shared/*` không import `features/*`. Một feature muốn dùng cái của feature khác thì qua **export công khai** (`index.ts`) của feature đó, hoặc đưa phần dùng chung xuống `shared/`.

Mỗi feature có `index.ts` liệt kê những gì được phép dùng bên ngoài.

## Các trang

| Route | Nội dung |
|---|---|
| `/` | Tổng quan: khối "Học tiếp" (bài đang dở, các bài trong chương, cột mốc), bảng tiến độ dạng danh sách, lưới hoạt động 14 ngày, tóm tắt lộ trình theo phần |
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
- Nháp code lưu trong `localStorage` theo ref bài tập để không mất khi tải lại; có nút "Đặt lại về starter" (hỏi xác nhận). Nháp hỏng hoặc chứa file lạ bị bỏ qua; chỉ file trong `editable` được gửi.
- Phím tắt: `Ctrl+Enter` (⌘ trên Mac) = Run, `Ctrl+Shift+Enter` = Check; `Ctrl+M` để phím Tab rời editor.
- Monaco tải khi mở bài tập đầu tiên (một chunk riêng); lý thuyết và câu hỏi không phải chờ nó.

### Trang Lab

- Hai tab "Terminal" và "Scratchpad", tab đang mở nằm trong URL (`?tool=scratch`). Mỗi công cụ mount lần đầu được hiện (xterm phải đo một phần tử đang hiển thị; scratchpad kéo theo Monaco), sau đó giữ mount khi ẩn: đổi tab không giết shell và không mất lịch sử cuộn. Rời trang Lab thì shell bị đóng.
- Terminal: trạng thái kết nối (đang kết nối, đã kết nối, đã ngắt kèm lý do theo mã đóng), "Phiên mới" (shell mới, nhận focus), "Xóa màn hình", tùy chọn chế độ trình đọc màn hình của xterm. Shell đầu tiên không tự lấy focus khi tải trang. Phiên đã ngắt không nhận gõ.
- Màu terminal từ token `--ansi-*`: mọi màu đạt 4.5:1 trên `--bg` (có test); trên nền sáng, "bright" là đậm hơn. Kích thước khung: `--terminal-h`, cột bên `--lab-side-w`.
- Scratchpad dùng `CodeEditor` và `RunOutput` do feature `exercise` export qua `index.ts`.
- Tab trong terminal mặc định gửi vào shell (tự hoàn thành). Cùng phím với Monaco (Ctrl+M, trên Mac Ctrl+Shift+M) bật/tắt để Tab chuyển focus ra ngoài; dòng hướng dẫn dưới terminal nói trạng thái hiện tại.
- Scratchpad: chọn Python hoặc C++, mã của từng ngôn ngữ lưu trong localStorage, `⌘/Ctrl+Enter` chạy (`POST /scratch/run`), không tính tiến độ.
- Panel "Máy" (`GET /system`): GPU trước tiên, rồi PyTorch/CUDA, Python, CPU, RAM, hệ thống, công cụ (`g++`, `nvcc`, `cmake`). Có nút làm mới. CPU và RAM ghi giới hạn của container trước, máy sau ("8 luồng (máy có 16)"), vì trong container `os.cpu_count()` và `/proc/meminfo` là số của VM; giới hạn không chặt hơn máy thì chỉ ghi số của máy. Kích thước ghi bằng GiB. Có GPU thì dưới tên GPU là số liệu sống (`GET /system/gpu` mỗi 2 giây, chỉ khi tab đang hiện): tải, VRAM (một chữ số thập phân cố định để số không nhảy) và công suất trên giới hạn có thanh nằm dưới giá trị, nhiệt độ; số GPU không báo thì bỏ dòng; nhiều GPU thì mỗi GPU có tiêu đề "GPU <index> · <tên>". Đọc lỗi, hoặc danh sách rỗng (`nvidia-smi` hỏng trong khi danh sách tĩnh có GPU), thì báo một dòng cố định, danh sách GPU vẫn giữ.

### Quy ước của lý thuyết

- `$$...$$` đứng riêng một dòng là công thức khối (renderer tự chuyển sang dạng nhiều dòng mà remark-math cần).
- Dòng `# Tiêu đề` đầu file bị bỏ, vì trang đã hiện tiêu đề bài làm `h1`; `#` ở chỗ khác hiển thị như `h2`.
- Directive nằm trong khối code thì là code, không được thay.

## Registry

Frontend có hai registry, tương ứng hai điểm mở rộng:

```ts
// features/quiz/questions/registry.ts
export const QUESTION_TYPES: Record<string, QuestionType> = {
  single: { label: "Chọn một", Body: SingleBody },
  multi: { label: "Chọn nhiều", Body: MultiBody },
  numeric: { label: "Tính số", Body: NumericBody },
  text: { label: "Trả lời ngắn", Body: TextBody },
  code_output: { label: "Đoán kết quả", Body: CodeOutputBody },
  ordering: { label: "Sắp xếp", initialAnswer: initialOrder, Body: OrderingBody },
  matching: { label: "Ghép cặp", Body: MatchingBody },
};

// features/widgets/registry.ts
export const WIDGETS: Record<string, ComponentType<WidgetProps>> = {
  "attention-matrix": AttentionMatrix,
  "cache-growth": CacheGrowth,
  "float-explorer": FloatExplorer,
  "kv-cache-calculator": KvCacheCalculator,
  "softmax-playground": SoftmaxPlayground,
};
```

Giao diện của một body câu hỏi (`questions/contract.ts`):

```ts
type QuestionBodyProps = {
  data: unknown;                                  // `data` công khai từ API; body tự kiểm tra hình dạng
  labelledBy: string;                             // id của đề bài, gắn nhãn cho nhóm control
  onAnswerChange(answer: unknown | null): void;   // null = chưa đủ để nộp
  graded: { correct: boolean; reveal: unknown } | null;  // có sau khi chấm: khóa input, hiện đáp án
};
```

Body chỉ lo **nhập** đáp án và **hiển thị** `reveal`; `QuestionCard` gửi, hiện kết luận và `explanation`, cho "Thử lại". Chấm điểm luôn ở backend. `data` sai hình dạng hoặc `type` lạ thì hiện khung báo lỗi nội dung thay vì làm hỏng cả trang. Mọi control trong body lấy từ `shared/ui`.

Giao diện widget (`widgets/contract.ts`): nhận `props` từ directive (JSON), tự kiểm tra (props sai thì dùng mặc định, không làm hỏng bài), tự chứa state, **không gọi API** (widget là minh họa thuần, chạy được offline và test được độc lập). Mỗi widget một thư mục trùng tên widget: `verify_content` lấy tên thư mục làm danh sách tên hợp lệ, và một test frontend bảo đảm registry khớp đúng các thư mục đó. Logic thuần dùng chung giữa các widget nằm ở file cấp gốc của feature (`float.ts`: mô phỏng FP32/FP16/BF16 chính xác từng bit, làm tròn ties-to-even; `format.ts`: in số theo kiểu dấu phẩy của bài học; `kvcache.ts`: kích thước KV cache cho MHA/GQA/MQA/MLA và sliding window, preset cấu hình model thật), không phải thư mục.

## Widget tương tác dự kiến

| Widget | Mục đích | Module dùng |
|---|---|---|
| `float-explorer` (đã có) | Chỉnh bit của FP32/FP16/BF16 và FP8 E5M2/E4M3 (E4M3 không có vô cực), thấy giá trị chính xác, sai số làm tròn, khoảng cách tới số kế tiếp, tràn | numerical-computing |
| `softmax-playground` (đã có) | Kéo logits và hằng số dịch c, so sánh softmax ngây thơ vs trừ max, mọi bước làm tròn theo định dạng đã chọn | numerical-computing |
| `attention-matrix` (đã có) | Q, K ngẫu nhiên có seed cố định; xem điểm hoặc trọng số, đổi d_k, bật/tắt chia √d_k và mask nhân quả, đo độ lệch chuẩn của điểm và độ "nhọn" của softmax | attention-kv-cache |
| `kv-cache-calculator` (đã có) | Chọn preset model thật hoặc tự nhập layer, head, KV head, head dim, latent (MLA), cửa sổ, dtype, độ dài, batch, ngân sách; ra byte mỗi token, mỗi chuỗi, cả batch, số chuỗi vừa ngân sách, và so với các biến thể MHA/GQA/MQA | attention-kv-cache |
| `cache-growth` (đã có) | Từng bước prefill rồi decode (kéo hoặc tự chạy): token nào được đưa vào model, ô K/V nào được ghi ở mỗi layer, và số phép chiếu, tích q·k có và không có cache | attention-kv-cache |
| `roofline` | Vẽ mô hình roofline, đặt phép toán lên đồ thị | perf-modeling |
| `matmul-tiling` | Hoạt họa duyệt ma trận theo hàng, theo block, cache hit/miss | perf-modeling |

## Design system

Hướng đã chốt (canvas thiết kế, hướng A "trắng tinh tế", xem ADR-013): giao diện tài liệu kỹ thuật hiện đại kiểu Vercel/Linear docs. Nền trắng, viền mảnh 1px, gần như không màu; màu chỉ xuất hiện khi mang nghĩa.

- **Theme sáng là mặc định.** Theme tối để sau (N2), làm bằng cách đổi giá trị cùng bộ token, không thêm token mới.
- Token ở `shared/ui/tokens.css`, component chỉ dùng `var(--...)`, không hard-code màu, cỡ chữ hay khoảng cách:

| Token | Giá trị | Dùng cho |
|---|---|---|
| `--bg` | `#FFFFFF` | Nền trang |
| `--bg-subtle` | `#FAFAFA` | Đầu bảng, khung phụ, panel bài tập |
| `--bg-hover` | `#F5F5F5` | Hover, mục đang chọn, code inline |
| `--line` / `--line-strong` | `#EAEAEA` / `#D4D4D4` | Viền, đường kẻ / viền ô nhập, nút phụ |
| `--text` / `--text-2` | `#171717` / `#404040` | Chữ chính, nút chính / đoạn lý thuyết |
| `--muted` / `--faint` | `#666666` / `#737373` | Chữ phụ / số dòng, mục đề cương (đạt AA 4,5:1); viền và icon mờ dùng `--faint-line` `#A3A3A3` |
| `--link` / `--focus` | `#0060DF` / `#0070F3` | Liên kết / viền focus |
| `--ok` / `--err` | `#16A34A` / `#E5484D` (chữ lỗi `#B42318`) | Đúng, pass, xong / sai, fail |

- Tag: CORE "Cốt lõi" chữ xanh dương trên nền xanh nhạt, PRACTICE "Thực hành" chữ tím trên nền tím nhạt, OPTIONAL "Tùy chọn" viền xám. Dùng nhất quán ở lộ trình, module, bài.
- Trạng thái (`done`, `in_progress`, `not_started`, `outline`) có **hình** riêng (tròn đầy có dấu tích, nửa tròn, vòng rỗng, vòng nét đứt) kèm chữ, không chỉ dựa vào màu.
- Font: Inter cho UI và lý thuyết (17px, dòng 28px, tối đa ~72 ký tự); JetBrains Mono chỉ cho code và đầu ra. Font tự host qua `@fontsource` (lab chạy offline được).
- Khoảng cách theo thang 4/8/12/16/20/24/32/40; bo góc 6 (ô nhỏ), 8 (nút, ô nhập), 12 (khung). Không đổ bóng, phân tầng bằng viền và `--bg-subtle`.
- **Control chỉ đến từ `shared/ui`**: `Button`/`ButtonLink`, `Checkbox`, `Select`, `SegmentedControl`, `TextInput`, `DisclosureButton`. Không dùng giao diện mặc định của trình duyệt: `Select` là combobox tự dựng theo mẫu WAI-ARIA (vì danh sách `<option>` gốc do hệ điều hành vẽ, không theo thiết kế được); `Checkbox` giữ `<input>` thật nhưng vẽ lại ô. ESLint cấm `<input>`, `<select>`, `<option>`, `<textarea>`, `<button>` thô trong `features/` và `app/`. Cần loại control mới thì thêm vào `shared/ui` trước, kèm test bàn phím.
- Tránh các dấu hiệu "giao diện AI": nhãn viết hoa giãn chữ, đánh số 01/02, chữ gradient, vòng tiến độ làm nội dung chính, emoji làm biểu tượng.
- Chuyển động 150 ms cho hover và mở rộng, tắt khi `prefers-reduced-motion`.
- Mọi điều khiển dùng được bằng bàn phím, có focus rõ; tương phản đạt WCAG AA.

## Quy ước dữ liệu

- Kiểu TypeScript được **sinh** từ OpenAPI của backend vào `shared/api/schema.gen.ts` (`make api-types`, không sửa tay); `shared/api/types.ts` đặt tên lại các kiểu cần dùng. Sửa DTO thì chạy `make api-types` và commit cả hai cùng lúc; `make api-types-check` báo lỗi khi lệch.
- Bộ lọc của trang (ví dụ lộ trình: `?tag=CORE&status=in_progress`) nằm trên URL để chia sẻ được và giữ khi tải lại.
- Sau mỗi thao tác ghi tiến độ (`answer`, `check`, `read`, milestone), invalidate các query: `lesson`, `module`, `roadmap`, `dashboard`.
- Không lưu trạng thái server (tiến độ, ghi chú) trong state cục bộ lâu dài; nguồn sự thật là API.
