import type { DashboardView, ModuleView, RoadmapView, SectionView } from "@/shared/api";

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
