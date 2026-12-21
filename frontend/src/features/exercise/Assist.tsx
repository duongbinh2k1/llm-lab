import { useEffect, useId, useRef, useState } from "react";
import { useHint, useSolution, type ExerciseView } from "@/shared/api";
import { CodeBlock, Markdown } from "@/shared/markdown";
import { Button } from "@/shared/ui";
import { editorLanguage } from "./CodeEditor";
import styles from "./Exercise.module.css";

type Props = { module: string; lesson: string; exercise: ExerciseView };

/** Hints open one at a time, in order (docs/06). */
export function Hints({ module, lesson, exercise }: Props) {
  const [hints, setHints] = useState<string[]>([]);
  const fetchHint = useHint(module, lesson, exercise.id);
  const listId = useId();
  if (exercise.hint_count === 0) return null;
  const more = hints.length < exercise.hint_count;
  return (
    <div className={styles.assist}>
      <p className="visually-hidden" role="status">
        {hints.length > 0 ? `Đã mở gợi ý ${String(hints.length)}` : ""}
      </p>
      {hints.length > 0 && (
        <ol id={listId} className={styles.hints} aria-label="Gợi ý">
          {hints.map((hint, i) => (
            <li key={i} className={styles.hint}>
              <span className={styles.hintIndex}>Gợi ý {i + 1}</span>
              <Markdown source={hint} variant="compact" />
            </li>
          ))}
        </ol>
      )}
      {more && (
        <Button
          variant="ghost"
          busy={fetchHint.isPending}
          onClick={() => {
            fetchHint.mutate(hints.length, {
              onSuccess: ({ hint }) => {
                setHints((current) => [...current, hint]);
              },
            });
          }}
        >
          {hints.length === 0 ? "Xem gợi ý" : "Gợi ý tiếp"} ({hints.length + 1}/{exercise.hint_count})
        </Button>
      )}
      {fetchHint.error && (
        <p className={styles.errorText} role="alert">
          Không tải được gợi ý: {fetchHint.error.message}
        </p>
      )}
    </div>
  );
}

/** The solution, shown only after an explicit confirmation. Viewing it does not mark the exercise passed. */
export function Solution({ module, lesson, exercise }: Props) {
  const [confirming, setConfirming] = useState(false);
  const solution = useSolution(module, lesson, exercise.id);
  // Each step replaces the control that had focus, so hand focus to what replaced it.
  const step = solution.data ? "shown" : confirming ? "confirming" : "closed";
  const target = useRef<HTMLElement | null>(null);
  const moved = useRef(false);
  useEffect(() => {
    if (moved.current) target.current?.focus();
    moved.current = true;
  }, [step]);
  const setTarget = (node: HTMLElement | null) => {
    target.current = node;
  };
  if (solution.data) {
    return (
      <section className={styles.assist} aria-label="Lời giải">
        <h3 ref={setTarget} tabIndex={-1} className={styles.streamTitle}>
          Lời giải
        </h3>
        {Object.entries(solution.data.files).map(([name, code]) => (
          <div key={name} className={styles.solutionFile}>
            <p className={styles.fileName}>{name}</p>
            <CodeBlock code={code} language={editorLanguage(name, exercise.runner)} />
          </div>
        ))}
      </section>
    );
  }
  if (!confirming) {
    return (
      <Button
        ref={setTarget}
        variant="ghost"
        onClick={() => {
          setConfirming(true);
        }}
      >
        Xem lời giải
      </Button>
    );
  }
  return (
    <div className={styles.confirm} role="group" aria-label="Xác nhận xem lời giải">
      <p>Xem lời giải bây giờ? Bài vẫn chỉ tính là đạt khi bạn tự nộp và qua test.</p>
      <div className={styles.confirmActions}>
        <Button
          ref={setTarget}
          variant="primary"
          busy={solution.isPending}
          onClick={() => {
            solution.mutate();
          }}
        >
          Xem lời giải
        </Button>
        <Button
          variant="ghost"
          onClick={() => {
            setConfirming(false);
          }}
        >
          Để sau
        </Button>
      </div>
      {solution.error && (
        <p className={styles.errorText} role="alert">
          Không tải được lời giải: {solution.error.message}
        </p>
      )}
    </div>
  );
}
