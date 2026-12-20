import { useState } from "react";
import { CodeBlock } from "@/shared/markdown";
import { TextArea, TextInput } from "@/shared/ui";
import type { QuestionBodyProps } from "./contract";
import { asNumericReveal, parseCode, parseNumeric } from "./data";
import { BrokenQuestion, CorrectAnswer, feedbackStyles } from "./Feedback";

type Graded = QuestionBodyProps["graded"];

function tone(graded: Graded) {
  if (!graded) return undefined;
  return graded.correct ? "ok" : "bad";
}

/** Decimal comma, no grouping: the same convention the learner types in (docs/03, `numeric`). */
const NUMBER = new Intl.NumberFormat("vi-VN", { maximumFractionDigits: 6, useGrouping: false });

/** `numeric`: the text as typed; the server parses "12,5", "1e3" and a trailing unit. */
export function NumericBody({ data, labelledBy, onAnswerChange, graded }: QuestionBodyProps) {
  const [text, setText] = useState("");
  const parsed = parseNumeric(data);
  if (!parsed) return <BrokenQuestion />;
  const reveal = graded ? asNumericReveal(graded.reveal) : null;
  return (
    <div className={feedbackStyles.stack}>
      <TextInput
        label="Câu trả lời"
        describedBy={labelledBy}
        hideLabel
        inputMode="decimal"
        autoComplete="off"
        placeholder="Ví dụ 12,5"
        hint="Dấu phẩy là dấu thập phân. Không dùng dấu phân cách hàng nghìn."
        suffix={parsed.unit}
        tone={tone(graded)}
        readOnly={graded !== null}
        value={text}
        onChange={(e) => {
          setText(e.target.value);
          onAnswerChange(e.target.value.trim() || null);
        }}
      />
      {reveal && !graded?.correct && (
        <CorrectAnswer>
          {NUMBER.format(reveal.value)}
          {reveal.unit ? ` ${reveal.unit}` : ""}
        </CorrectAnswer>
      )}
    </div>
  );
}

/** `text`: a short answer, compared without case or extra spaces. */
export function TextBody({ labelledBy, onAnswerChange, graded }: QuestionBodyProps) {
  const [text, setText] = useState("");
  const reveal = graded && typeof graded.reveal === "string" ? graded.reveal : null;
  return (
    <div className={feedbackStyles.stack}>
      <TextInput
        label="Câu trả lời"
        describedBy={labelledBy}
        hideLabel
        autoComplete="off"
        spellCheck={false}
        tone={tone(graded)}
        readOnly={graded !== null}
        value={text}
        onChange={(e) => {
          setText(e.target.value);
          onAnswerChange(e.target.value.trim() ? e.target.value : null);
        }}
      />
      {reveal !== null && !graded?.correct && <CorrectAnswer>{reveal}</CorrectAnswer>}
    </div>
  );
}

/** `code_output`: what the snippet prints, compared line by line. */
export function CodeOutputBody({ data, labelledBy, onAnswerChange, graded }: QuestionBodyProps) {
  const [text, setText] = useState("");
  const parsed = parseCode(data);
  if (!parsed) return <BrokenQuestion />;
  const reveal = graded && typeof graded.reveal === "string" ? graded.reveal : null;
  return (
    <div className={feedbackStyles.stack}>
      <CodeBlock code={parsed.code} language={undefined} />
      <TextArea
        label="Chương trình in ra"
        describedBy={labelledBy}
        mono
        rows={3}
        autoComplete="off"
        tone={tone(graded)}
        readOnly={graded !== null}
        value={text}
        onChange={(e) => {
          setText(e.target.value);
          onAnswerChange(e.target.value.trim() ? e.target.value : null);
        }}
      />
      {reveal !== null && !graded?.correct && (
        <div className={feedbackStyles.stack}>
          <p className={feedbackStyles.answer}>Kết quả đúng:</p>
          <CodeBlock code={reveal} language={undefined} />
        </div>
      )}
    </div>
  );
}
