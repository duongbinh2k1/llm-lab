/** Writes that a learner makes inside a lesson or the Lab. Progress writes refetch what they change; run/hints/solution/scratch do not. */
import { useMutation } from "@tanstack/react-query";
import { apiGet, apiPath, apiSend } from "./client";
import { useInvalidateProgress } from "./queries";
import type { AnswerResult, CheckResult, HintView, ProcessResult, SolutionView, SourceFiles } from "./types";

function lessonPath(module: string, lesson: string, ...rest: string[]): string {
  return apiPath("modules", module, "lessons", lesson, ...rest);
}

export function useMarkRead(module: string, lesson: string) {
  const invalidate = useInvalidateProgress(module);
  return useMutation({
    mutationFn: () => apiSend<undefined>("POST", lessonPath(module, lesson, "read")),
    onSuccess: invalidate,
  });
}

export function useAnswer(module: string, lesson: string, question: string) {
  const invalidate = useInvalidateProgress(module);
  return useMutation({
    mutationFn: (answer: unknown) =>
      apiSend<AnswerResult>("POST", lessonPath(module, lesson, "questions", question, "answer"), { answer }),
    onSuccess: invalidate,
  });
}

export function useRunExercise(module: string, lesson: string, exercise: string) {
  return useMutation({
    mutationFn: (files: SourceFiles) =>
      apiSend<ProcessResult>("POST", lessonPath(module, lesson, "exercises", exercise, "run"), { files }),
  });
}

export function useCheckExercise(module: string, lesson: string, exercise: string) {
  const invalidate = useInvalidateProgress(module);
  return useMutation({
    mutationFn: (files: SourceFiles) =>
      apiSend<CheckResult>("POST", lessonPath(module, lesson, "exercises", exercise, "check"), { files }),
    onSuccess: invalidate,
  });
}

export function useHint(module: string, lesson: string, exercise: string) {
  return useMutation({
    mutationFn: (index: number) =>
      apiGet<HintView>(`${lessonPath(module, lesson, "exercises", exercise, "hints")}/${index}`),
  });
}

export function useSolution(module: string, lesson: string, exercise: string) {
  return useMutation({
    mutationFn: () => apiGet<SolutionView>(lessonPath(module, lesson, "exercises", exercise, "solution")),
  });
}

/** Free-form code from the Lab scratchpad; never touches progress. */
export function useRunScratch() {
  return useMutation({
    mutationFn: ({ language, code }: { language: string; code: string }) =>
      apiSend<ProcessResult>("POST", "/scratch/run", { language, code }),
  });
}
