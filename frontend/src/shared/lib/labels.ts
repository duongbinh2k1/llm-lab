import type { LessonStatus, SectionStatus, Tag } from "@/shared/api";

export const TAG_LABEL: Record<Tag, string> = {
  CORE: "Cốt lõi",
  PRACTICE: "Thực hành",
  OPTIONAL: "Tùy chọn",
};

export const STATUS_LABEL: Record<SectionStatus | LessonStatus, string> = {
  done: "Xong",
  in_progress: "Đang học",
  not_started: "Chưa học",
  outline: "Đề cương",
};
