import { useId, useRef, useState } from "react";
import type { ExerciseView } from "@/shared/api";
import { Markdown } from "@/shared/markdown";
import { Button, Tabs, tabPanelProps } from "@/shared/ui";
import { Hints, Solution } from "./Assist";
import { CodeEditor, editorLanguage } from "./CodeEditor";
import { KIND_LABEL } from "./labels";
import { CheckOutput, resultSummary, RunOutput } from "./Output";
import { useExerciseSession } from "./useExerciseSession";
import styles from "./Exercise.module.css";

type Props = { module: string; lesson: string; exercise: ExerciseView; onClose?: () => void };

const IS_MAC = typeof navigator !== "undefined" && /Mac|iPhone|iPad/.test(navigator.userAgent);
const SHORTCUT = IS_MAC ? "⌘" : "Ctrl";
/** Monaco's "toggle Tab moves focus" binding differs per platform. */
const TAB_TRAP_KEY = IS_MAC ? "Ctrl+Shift+M" : "Ctrl+M";

/** The practice panel for one exercise: instructions, editor, Run/Check, results, hints and solution. */
export function ExerciseWorkspace({ module, lesson, exercise, onClose }: Props) {
  const session = useExerciseSession(module, lesson, exercise);
  const [confirmReset, setConfirmReset] = useState(false);
  const titleId = useId();
  const tabsId = useId();
  const language = editorLanguage(exercise.runner);
  const fileNames = Object.keys(session.files);
  const editable = session.isEditable(session.active);
  const help = `${SHORTCUT}+Enter chạy thử · ${SHORTCUT}+Shift+Enter kiểm tra · ${TAB_TRAP_KEY} để phím Tab rời khỏi editor`;
  const resetButton = useRef<HTMLButtonElement>(null);
  const cancelButton = useRef<HTMLButtonElement>(null);
  const title = useRef<HTMLHeadingElement>(null);
  const status = session.running
    ? "Đang chạy thử…"
    : session.checking
      ? "Đang kiểm tra…"
      : session.last
        ? resultSummary(session.last)
        : "";

  return (
    <section className={styles.workspace} aria-labelledby={titleId}>
      <header className={styles.workspaceHead}>
        <div>
          <p className={styles.eyebrow}>
            {KIND_LABEL[exercise.kind]} · {exercise.runner}
          </p>
          <h2 ref={title} id={titleId} className={styles.workspaceTitle} tabIndex={-1}>
            {exercise.title}
          </h2>
        </div>
        {onClose && (
          <Button variant="ghost" onClick={onClose}>
            Đóng
          </Button>
        )}
      </header>

      <Markdown source={exercise.instructions} variant="compact" />

      {fileNames.length > 1 && (
        <Tabs
          label="File"
          idBase={tabsId}
          mono
          value={session.active}
          items={fileNames.map((name) => ({ value: name, label: session.isEditable(name) ? name : `${name} (chỉ đọc)` }))}
          onChange={session.setActive}
        />
      )}
      <div {...(fileNames.length > 1 ? tabPanelProps(tabsId, session.active) : {})} tabIndex={-1}>
        {fileNames.length === 1 && <p className={styles.fileName}>{session.active}</p>}
        <CodeEditor
          key={exercise.id}
          scope={`${module}/${lesson}/${exercise.id}`}
          files={session.files}
          active={session.active}
          language={language}
          // Monaco owns its input's ARIA attributes (aria-describedby does not stick), so the help rides in the label.
          label={`${session.active}, ${exercise.title}. ${help}`}
          readOnly={!editable}
          onChange={session.edit}
          onRun={session.run}
          onCheck={session.check}
        />
        <p className={styles.help} aria-hidden="true">
          {help}
        </p>
      </div>

      <div className={styles.toolbar}>
        <Button variant="secondary" busy={session.running || session.checking} onClick={session.run}>
          {session.running ? "Đang chạy…" : "Chạy thử"}
        </Button>
        <Button variant="primary" busy={session.running || session.checking} onClick={session.check}>
          {session.checking ? "Đang kiểm tra…" : "Kiểm tra"}
        </Button>
        <span className={styles.toolbarSpacer} />
        {confirmReset ? (
          <span className={styles.inlineConfirm} role="group" aria-label="Xác nhận đặt lại">
            <span>Xóa bản nháp?</span>
            <Button
              variant="secondary"
              onClick={() => {
                session.reset();
                setConfirmReset(false);
                // The reset button is disabled now (nothing to reset), so focus the exercise itself.
                title.current?.focus();
              }}
            >
              Đặt lại
            </Button>
            <Button
              ref={(node) => {
                cancelButton.current = node;
                node?.focus();
              }}
              variant="ghost"
              onClick={() => {
                setConfirmReset(false);
                requestAnimationFrame(() => resetButton.current?.focus());
              }}
            >
              Hủy
            </Button>
          </span>
        ) : (
          <Button
            ref={resetButton}
            variant="ghost"
            disabled={!session.isDirty}
            onClick={() => {
              setConfirmReset(true);
            }}
          >
            Đặt lại về starter
          </Button>
        )}
      </div>

      <p className="visually-hidden" role="status">
        {status}
      </p>
      <div className={styles.results}>
        {session.last?.kind === "run" && <RunOutput result={session.last.result} />}
        {session.last?.kind === "check" && <CheckOutput report={session.last.result.report} />}
      </div>
      {session.error && (
        <p className={styles.errorText} role="alert">
          Không chạy được: {session.error.message}
        </p>
      )}

      <div className={styles.assistRow}>
        <Hints module={module} lesson={lesson} exercise={exercise} />
        <Solution module={module} lesson={lesson} exercise={exercise} language={language} />
      </div>
    </section>
  );
}
