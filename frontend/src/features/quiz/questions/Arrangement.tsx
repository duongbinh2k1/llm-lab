import { useState } from "react";
import { Markdown, plainText } from "@/shared/markdown";
import { ReorderList, Select, type ReorderItem } from "@/shared/ui";
import type { QuestionBodyProps } from "./contract";
import { asStringList, asStringMap, parseItems, parsePairs, type Item } from "./data";
import { BrokenQuestion, Mark } from "./Feedback";
import styles from "./Arrangement.module.css";

/** `ordering`: item ids in the learner's order. It starts complete, in the shuffled order the server sent. */
export function initialOrder(data: unknown): string[] | null {
  return parseItems(data)?.items.map((i) => i.id) ?? null;
}

function byId(items: readonly Item[]): Map<string, Item> {
  return new Map(items.map((i) => [i.id, i]));
}

export function OrderingBody({ data, labelledBy, onAnswerChange, graded }: QuestionBodyProps) {
  const parsed = parseItems(data);
  const [order, setOrder] = useState<string[]>(() => initialOrder(data) ?? []);
  if (!parsed) return <BrokenQuestion />;
  const items = byId(parsed.items);
  const answer = graded ? asStringList(graded.reveal) : null;
  const rows = order.flatMap((id, index): ReorderItem[] => {
    const item = items.get(id);
    if (!item) return [];
    const row: ReorderItem = { id, text: item.text, label: <Markdown source={item.text} variant="inline" /> };
    if (!answer) return [row];
    const right = answer.indexOf(id);
    return [
      right === index
        ? { ...row, tone: "ok", adornment: <Mark ok>Đúng chỗ</Mark> }
        : { ...row, tone: "bad", adornment: <Mark ok={false}>{`Vị trí đúng: ${String(right + 1)}`}</Mark> },
    ];
  });
  return (
    <ReorderList
      labelledBy={labelledBy}
      items={rows}
      locked={graded !== null}
      onChange={(next) => {
        setOrder(next);
        onAnswerChange(next);
      }}
    />
  );
}

/** `matching`: `{ leftId: rightId }`, complete only when every left item has a partner. */
export function MatchingBody({ data, labelledBy, onAnswerChange, graded }: QuestionBodyProps) {
  const [pairs, setPairs] = useState<Record<string, string>>({});
  const parsed = parsePairs(data);
  if (!parsed) return <BrokenQuestion />;
  const rights = byId(parsed.right);
  const options = parsed.right.map((r) => ({ value: r.id, label: r.text }));
  const answer = graded ? asStringMap(graded.reveal) : null;
  return (
    <div role="group" aria-labelledby={labelledBy} className={styles.pairs}>
      {parsed.left.map((left) => {
        const chosen = pairs[left.id] ?? null;
        const correct = answer?.[left.id];
        const isRight = answer !== null && chosen === correct;
        return (
          <div key={left.id} className={styles.pair}>
            <span className={styles.left} id={`${labelledBy}-${left.id}`}>
              <Markdown source={left.text} variant="inline" />
            </span>
            <div className={styles.right}>
              <Select
                label={plainText(left.text)}
                hideLabel
                block
                value={chosen}
                options={options}
                locked={graded !== null}
                tone={answer === null ? undefined : isRight ? "ok" : "bad"}
                onChange={(value) => {
                  const next = { ...pairs, [left.id]: value };
                  setPairs(next);
                  onAnswerChange(parsed.left.every((l) => next[l.id] !== undefined) ? next : null);
                }}
              />
              {answer !== null && isRight && <Mark ok>Đúng</Mark>}
              {answer !== null && !isRight && correct !== undefined && (
                <Mark ok>{`Đáp án: ${rights.get(correct)?.text ?? "?"}`}</Mark>
              )}
            </div>
          </div>
        );
      })}
    </div>
  );
}
