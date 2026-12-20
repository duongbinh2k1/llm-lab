import type { ComponentType } from "react";

/**
 * What every question type provides (docs/06, "Registry"). A type only collects an answer and shows the reveal;
 * grading always happens on the server.
 */
export type QuestionBodyProps = {
  /** The question's public `data`, unvalidated: each type checks its own shape. */
  data: unknown;
  /** id of the prompt, to label the control group. */
  labelledBy: string;
  /** Called with the answer to send, or null while it is not complete enough to submit. */
  onAnswerChange: (answer: unknown) => void;
  /** Present once graded: the inputs lock and the correct answer is shown. */
  graded: { correct: boolean; reveal: unknown } | null;
};

export type QuestionType = {
  /** Short Vietnamese name of how to answer, shown on the card ("Chọn một"). */
  label: string;
  /** The answer before the learner touches anything; only types that start complete (ordering) need it. */
  initialAnswer?: (data: unknown) => unknown;
  Body: ComponentType<QuestionBodyProps>;
};
