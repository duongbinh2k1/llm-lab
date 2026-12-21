import { CodeEditor, editorLanguage, RunOutput } from "@/features/exercise";
import { MOD_KEY, TAB_TRAP_KEY } from "@/shared/lib/platform";
import { Button, SegmentedControl } from "@/shared/ui";
import { LANGUAGE_ORDER, LANGUAGES } from "./languages";
import { useScratchpad } from "./useScratchpad";
import styles from "./Scratchpad.module.css";

const HELP = `${MOD_KEY}+Enter chạy · ${TAB_TRAP_KEY} để phím Tab rời khỏi editor`;
const OPTIONS = LANGUAGE_ORDER.map((value) => ({ value, label: LANGUAGES[value].label }));

/** Free-form Python or C++ run in a temporary folder; nothing here counts toward progress (docs/04). */
export function Scratchpad() {
  const pad = useScratchpad();
  const spec = LANGUAGES[pad.language];
  const status = pad.running ? "Đang chạy…" : pad.last ? `Chạy xong, mã thoát ${String(pad.last.returncode)}` : "";

  return (
    <div className={styles.pad}>
      <div className={styles.bar}>
        <SegmentedControl label="Ngôn ngữ" value={pad.language} options={OPTIONS} onChange={pad.choose} />
        <span className={styles.file}>{spec.file}</span>
        <span className={styles.spacer} />
        <Button variant="ghost" disabled={pad.isStarter} onClick={pad.reset}>
          Về mã mẫu
        </Button>
        <Button variant="primary" busy={pad.running} onClick={pad.run}>
          {pad.running ? "Đang chạy…" : "Chạy"}
        </Button>
      </div>
      <CodeEditor
        scope="scratch"
        files={{ [spec.file]: pad.code }}
        active={spec.file}
        language={editorLanguage(pad.language)}
        // Monaco owns its input's ARIA attributes, so the help rides in the label (as in exercises).
        label={`Scratchpad ${spec.label}, ${spec.file}. ${HELP}`}
        onChange={(_, code) => {
          pad.edit(code);
        }}
        onRun={pad.run}
      />
      <p className={styles.help} aria-hidden="true">
        {HELP}
      </p>
      <p className="visually-hidden" role="status">
        {status}
      </p>
      {pad.error && (
        <p className={styles.error} role="alert">
          Không chạy được: {pad.error.message}
        </p>
      )}
      {pad.last && <RunOutput result={pad.last} />}
    </div>
  );
}
