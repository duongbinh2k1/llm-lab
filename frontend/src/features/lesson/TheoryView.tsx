import { Fragment } from "react";
import type { ExerciseView, LessonView, QuestionView } from "@/shared/api";
import { ExerciseCard } from "@/features/exercise";
import { QuestionCard } from "@/features/quiz";
import { WidgetSlot } from "@/features/widgets";
import { Markdown } from "@/shared/markdown";
import { Callout } from "./Callout";
import type { TheoryBlock } from "./theory";
import styles from "./Lesson.module.css";

type Props = {
  lesson: LessonView;
  blocks: readonly TheoryBlock[];
  openExercise: string | null;
  onOpenExercise: (id: string) => void;
};

function Missing({ children }: { children: string }) {
  return <p className={styles.missing}>{children}</p>;
}

/** The theory in document order, with each directive replaced by what it names. */
export function TheoryView({ lesson, blocks, openExercise, onOpenExercise }: Props) {
  const questions = new Map<string, QuestionView>(lesson.questions.map((q) => [q.id, q]));
  const exercises = new Map<string, ExerciseView>(lesson.exercises.map((e) => [e.id, e]));

  const render = (block: TheoryBlock) => {
    switch (block.kind) {
      case "markdown":
        return <Markdown source={block.source} />;
      case "callout":
        return <Callout tone={block.tone} source={block.source} />;
      case "widget":
        return <WidgetSlot name={block.name} props={block.props} />;
      case "invalid":
        return <Missing>{`Dòng ${String(block.line)}: ${block.message}`}</Missing>;
      case "question": {
        const question = questions.get(block.id);
        return question ? (
          <QuestionCard module={lesson.module_id} lesson={lesson.id} question={question} />
        ) : (
          <Missing>{`Không có câu hỏi "${block.id}" trong quiz.yaml.`}</Missing>
        );
      }
      case "exercise": {
        const exercise = exercises.get(block.id);
        return exercise ? (
          <ExerciseCard
            exercise={exercise}
            open={openExercise === exercise.id}
            onOpen={() => {
              onOpenExercise(exercise.id);
            }}
          />
        ) : (
          <Missing>{`Không có bài tập "${block.id}".`}</Missing>
        );
      }
    }
  };

  return (
    <div className={styles.theory}>
      {blocks.map((block, i) => (
        <Fragment key={i}>{render(block)}</Fragment>
      ))}
    </div>
  );
}
