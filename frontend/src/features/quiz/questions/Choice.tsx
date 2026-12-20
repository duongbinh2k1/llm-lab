import { useState } from "react";
import { Markdown } from "@/shared/markdown";
import { ChoiceGroup, type ChoiceOption } from "@/shared/ui";
import type { QuestionBodyProps } from "./contract";
import { asIndex, asIndexList, parseOptions } from "./data";
import { BrokenQuestion, Mark } from "./Feedback";

function verdict(isAnswer: boolean, isPicked: boolean): Pick<ChoiceOption<string>, "tone" | "adornment"> {
  if (isAnswer && isPicked) return { tone: "ok", adornment: <Mark ok>Đúng</Mark> };
  if (isAnswer) return { tone: "ok", adornment: <Mark ok>Đáp án</Mark> };
  if (isPicked) return { tone: "bad", adornment: <Mark ok={false}>Sai</Mark> };
  return {};
}

function optionsOf(texts: readonly string[], picked: ReadonlySet<number>, answers: ReadonlySet<number> | null) {
  return texts.map((text, i): ChoiceOption<string> => ({
    value: String(i),
    label: <Markdown source={text} variant="inline" />,
    ...(answers ? verdict(answers.has(i), picked.has(i)) : {}),
  }));
}

/** `single`: one option index. */
export function SingleBody({ data, labelledBy, onAnswerChange, graded }: QuestionBodyProps) {
  const [picked, setPicked] = useState<number | null>(null);
  const parsed = parseOptions(data);
  if (!parsed) return <BrokenQuestion />;
  const answer = graded ? asIndex(graded.reveal) : null;
  return (
    <ChoiceGroup
      labelledBy={labelledBy}
      value={picked === null ? null : String(picked)}
      options={optionsOf(parsed.options, new Set(picked === null ? [] : [picked]), graded ? new Set(answer === null ? [] : [answer]) : null)}
      disabled={graded !== null}
      onChange={(v) => {
        setPicked(Number(v));
        onAnswerChange(Number(v));
      }}
    />
  );
}

/** `multi`: the full set of option indices. */
export function MultiBody({ data, labelledBy, onAnswerChange, graded }: QuestionBodyProps) {
  const [picked, setPicked] = useState<number[]>([]);
  const parsed = parseOptions(data);
  if (!parsed) return <BrokenQuestion />;
  return (
    <ChoiceGroup
      multiple
      labelledBy={labelledBy}
      value={picked.map(String)}
      options={optionsOf(parsed.options, new Set(picked), graded ? new Set(asIndexList(graded.reveal)) : null)}
      disabled={graded !== null}
      onChange={(values) => {
        const next = values.map(Number).sort((a, b) => a - b);
        setPicked(next);
        onAnswerChange(next.length > 0 ? next : null);
      }}
    />
  );
}
