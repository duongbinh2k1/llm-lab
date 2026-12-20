import type { DashboardView, LessonView, ModuleView, RoadmapView, SectionView } from "@/shared/api";

const progress = (done: number, total: number) => ({
  done,
  total,
  percent: total ? Math.round((100 * done) / total) : 0,
});

function section(overrides: Partial<SectionView> & Pick<SectionView, "id" | "title" | "tag">): SectionView {
  return {
    summary: `${overrides.title} summary`,
    topics: ["topic a"],
    project: "a project",
    milestones: ["a milestone"],
    module: null,
    status: "outline",
    progress: progress(0, 0),
    ...overrides,
  };
}

export const roadmap: RoadmapView = {
  progress: progress(4, 12),
  phases: [
    {
      id: "core",
      title: "I. Core Foundations",
      progress: progress(4, 12),
      sections: [
        section({ id: "tooling", title: "0. Tooling & Environment", tag: "CORE" }),
        section({
          id: "numerical-computing",
          title: "2.6 Numerical Computing",
          tag: "CORE",
          module: "numerical-computing",
          status: "in_progress",
          progress: progress(4, 12),
        }),
      ],
    },
    {
      id: "dl",
      title: "III. Deep Learning",
      progress: progress(0, 0),
      sections: [
        section({ id: "cv", title: "6. Computer Vision", tag: "OPTIONAL" }),
        section({ id: "rag", title: "10. RAG & Agents", tag: "PRACTICE" }),
      ],
    },
  ],
};

export const module: ModuleView = {
  id: "numerical-computing",
  title: "Numerical Computing",
  summary: "Floats.",
  section: "numerical-computing",
  tag: "CORE",
  estimated_hours: 6,
  prerequisites: [],
  progress: progress(4, 12),
  lessons: [
    {
      id: "stable-softmax",
      title: "Softmax ổn định số",
      summary: "Vì sao softmax trả NaN.",
      estimated_minutes: 45,
      status: "in_progress",
      progress: progress(4, 12),
    },
  ],
  milestones: [
    { index: 0, text: "Giải thích phép cộng float.", done: true },
    { index: 1, text: "Tự viết online softmax.", done: false },
  ],
};

const days = Array.from({ length: 14 }, (_, i) => ({
  day: `2026-12-${String(8 + i).padStart(2, "0")}`,
  count: i === 13 ? 5 : 0,
}));

export const dashboard: DashboardView = {
  progress: progress(4, 12),
  lessons: progress(0, 1),
  milestones: progress(1, 2),
  streak: 1,
  activity: days,
  resume: {
    module_id: "numerical-computing",
    module_title: "Numerical Computing",
    lesson_id: "stable-softmax",
    title: "Softmax ổn định số",
  },
  next_up: null,
};

const unanswered = { attempts: 0, passed: false };

export const lessonTheory = [
  "## Vì sao softmax hỏng",
  "",
  "Công thức $e^{x}$ tràn với `x = 1000`.",
  "",
  "```python",
  ":::question single-q",
  "print(1)",
  "```",
  "",
  ":::question single-q",
  "",
  ":::note",
  "bf16 có 8 bit mũ.",
  ":::",
  "",
  ":::exercise implement-softmax",
  "",
  ":::widget float-explorer {\"format\": \"fp16\"}",
  "",
  "<script>alert(1)</script>",
  "",
  "## Tóm tắt",
].join("\n");

export const lesson: LessonView = {
  id: "stable-softmax",
  module_id: "numerical-computing",
  module_title: "Numerical Computing",
  title: "Softmax ổn định số",
  summary: "Vì sao softmax ngây thơ trả NaN.",
  estimated_minutes: 45,
  objectives: ["Tính được ngưỡng tràn số."],
  theory: lessonTheory,
  read: false,
  status: "in_progress",
  progress: { done: 1, total: 10, percent: 10 },
  prev: null,
  next: { module_id: "numerical-computing", lesson_id: "online-softmax", module_title: "Numerical Computing", title: "Online softmax" },
  questions: [
    { id: "single-q", type: "single", prompt: "Vì sao `exp(1000)` lỗi?", hint: "Nhớ giới hạn float32.", data: { options: ["Tràn thành inf", "Về 0"] }, state: unanswered },
    { id: "multi-q", type: "multi", prompt: "Chọn các định dạng 16 bit", hint: null, data: { options: ["fp16", "bf16", "fp32"] }, state: unanswered },
    { id: "numeric-q", type: "numeric", prompt: "Ngưỡng tràn fp32?", hint: null, data: { unit: null }, state: { attempts: 2, passed: true } },
    { id: "text-q", type: "text", prompt: "Tên hàm?", hint: null, data: {}, state: unanswered },
    { id: "output-q", type: "code_output", prompt: "In ra gì?", hint: null, data: { code: "print(1 + 1)" }, state: unanswered },
    {
      id: "order-q",
      type: "ordering",
      prompt: "Sắp các bước",
      hint: null,
      data: { items: [{ id: "b", text: "Lấy exp" }, { id: "a", text: "Trừ max" }, { id: "c", text: "Chia tổng" }] },
      state: unanswered,
    },
    {
      id: "match-q",
      type: "matching",
      prompt: "Ghép định dạng với số bit mũ",
      hint: null,
      data: { left: [{ id: "l1", text: "fp16" }, { id: "l2", text: "bf16" }], right: [{ id: "r2", text: "8" }, { id: "r1", text: "5" }] },
      state: unanswered,
    },
  ],
  exercises: [
    {
      id: "implement-softmax",
      title: "Cài đặt softmax ổn định",
      kind: "implement",
      runner: "python",
      instructions: "Hoàn thành `softmax(x)`.",
      files: { "softmax.py": "def softmax(x):\n    pass\n", "helpers.py": "EPS = 1e-9\n" },
      editable: ["softmax.py"],
      entry: "softmax.py",
      hint_count: 2,
      state: unanswered,
    },
  ],
};
