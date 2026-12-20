import type { LessonView } from "@/shared/api";

export type LessonTally = { questionsPassed: number; questions: number; exercisesPassed: number; exercises: number };

export function tally(lesson: LessonView): LessonTally {
  return {
    questionsPassed: lesson.questions.filter((q) => q.state.passed).length,
    questions: lesson.questions.length,
    exercisesPassed: lesson.exercises.filter((e) => e.state.passed).length,
    exercises: lesson.exercises.length,
  };
}
