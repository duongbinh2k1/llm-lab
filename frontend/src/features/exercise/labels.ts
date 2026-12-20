import type { ExerciseKind, ExerciseView, LessonView } from "@/shared/api";

export const KIND_LABEL: Readonly<Record<ExerciseKind, string>> = {
  implement: "Cài đặt",
  debug: "Sửa lỗi",
  benchmark: "Đo hiệu năng",
};

export function exerciseStatus(exercise: ExerciseView): LessonView["status"] {
  if (exercise.state.passed) return "done";
  return exercise.state.attempts > 0 ? "in_progress" : "not_started";
}
