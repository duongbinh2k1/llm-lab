/**
 * Question types by the `type` field of quiz.yaml. Adding a type = one body file + one line here,
 * mirroring backend default_registry() (docs/06, "Registry"). No branching on type anywhere else.
 */
import { MatchingBody, OrderingBody, initialOrder } from "./Arrangement";
import { MultiBody, SingleBody } from "./Choice";
import type { QuestionType } from "./contract";
import { CodeOutputBody, NumericBody, TextBody } from "./FreeText";

export const QUESTION_TYPES: Readonly<Record<string, QuestionType>> = {
  single: { label: "Chọn một", Body: SingleBody },
  multi: { label: "Chọn nhiều", Body: MultiBody },
  numeric: { label: "Tính số", Body: NumericBody },
  text: { label: "Trả lời ngắn", Body: TextBody },
  code_output: { label: "Đoán kết quả", Body: CodeOutputBody },
  ordering: { label: "Sắp xếp", initialAnswer: initialOrder, Body: OrderingBody },
  matching: { label: "Ghép cặp", Body: MatchingBody },
};

export function questionType(type: string): QuestionType | null {
  return Object.hasOwn(QUESTION_TYPES, type) ? (QUESTION_TYPES[type] ?? null) : null;
}
