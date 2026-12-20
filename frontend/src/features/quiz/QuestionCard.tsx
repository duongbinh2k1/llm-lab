import { useId, useState } from "react";
import { useAnswer, type QuestionView } from "@/shared/api";
import { Markdown } from "@/shared/markdown";
import { Button, DisclosureButton } from "@/shared/ui";
import { BrokenQuestion } from "./questions/Feedback";
import { questionType } from "./questions/registry";
import styles from "./Quiz.module.css";

type Props = { module: string; lesson: string; question: QuestionView };

function attemptsLabel(attempts: number): string {
  return attempts === 1 ? "1 lần thử" : `${String(attempts)} lần thử`;
}

/** One question: collect an answer with the type's body, grade it on the server, show the verdict and why. */
export function QuestionCard({ module, lesson, question }: Props) {
  const promptId = useId();
  const hintId = useId();
  const type = questionType(question.type);
  const [answer, setAnswer] = useState<unknown>(() => type?.initialAnswer?.(question.data) ?? null);
  const [showHint, setShowHint] = useState(false);
  const submit = useAnswer(module, lesson, question.id);
  const result = submit.data ?? null;
  const graded = result ? { correct: result.correct, reveal: result.reveal } : null;
  const attempts = result?.attempts ?? question.state.attempts;
  const passed = result?.correct ?? question.state.passed;

  return (
    <article className={styles.card} aria-labelledby={promptId} data-question={question.id}>
      <header className={styles.head}>
        <span className={styles.kind}>{type?.label ?? question.type}</span>
        {attempts > 0 && (
          <span className={passed ? styles.passed : styles.attempts}>
            {passed ? `Đã đúng · ${attemptsLabel(attempts)}` : attemptsLabel(attempts)}
          </span>
        )}
      </header>
      <div id={promptId} className={styles.prompt}>
        <Markdown source={question.prompt} variant="compact" />
      </div>

      {type ? (
        <type.Body data={question.data} labelledBy={promptId} onAnswerChange={setAnswer} graded={graded} />
      ) : (
        <BrokenQuestion />
      )}

      <div className={styles.actions}>
        {graded ? (
          <Button
            onClick={() => {
              submit.reset();
            }}
          >
            {graded.correct ? "Trả lời lại" : "Thử lại"}
          </Button>
        ) : (
          <Button
            variant="primary"
            disabled={!type || answer === null}
            busy={submit.isPending}
            onClick={() => {
              submit.mutate(answer);
            }}
          >
            {submit.isPending ? "Đang chấm…" : "Kiểm tra"}
          </Button>
        )}
        {question.hint && !graded && (
          <DisclosureButton
            expanded={showHint}
            controls={hintId}
            onToggle={() => {
              setShowHint((v) => !v);
            }}
          >
            Gợi ý
          </DisclosureButton>
        )}
      </div>

      {question.hint && !graded && (
        <div id={hintId} className={styles.hint} hidden={!showHint}>
          <Markdown source={question.hint} variant="compact" />
        </div>
      )}

      <div role="status" className={styles.live}>
        {result && (
          <div className={result.correct ? styles.verdictOk : styles.verdictBad}>
            <p className={styles.verdictTitle}>{result.correct ? "Chính xác." : "Chưa đúng."}</p>
            <Markdown source={result.explanation} variant="compact" />
          </div>
        )}
      </div>
      {submit.error && (
        <p className={styles.error} role="alert">
          Không chấm được: {submit.error.message}
        </p>
      )}
    </article>
  );
}
