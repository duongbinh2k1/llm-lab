import { useId, useRef, useState } from "react";
import "@xterm/xterm/css/xterm.css";
import { cx } from "@/shared/lib/cx";
import { TAB_TRAP_KEY } from "@/shared/lib/platform";
import { Button, Checkbox } from "@/shared/ui";
import { useTerminalSession, type TerminalStatus } from "./useTerminalSession";
import styles from "./Terminal.module.css";

const STATUS_LABEL: Record<TerminalStatus["kind"], string> = {
  connecting: "Đang kết nối…",
  open: "Đã kết nối",
  ended: "Đã ngắt",
};

type SessionProps = {
  screenReader: boolean;
  autoFocus: boolean;
  onScreenReader: (on: boolean) => void;
  onRestart: () => void;
};

/** One shell: mounted for its whole life, so a new session is a new instance of this component. */
function TerminalSession({ screenReader, autoFocus, onScreenReader, onRestart }: SessionProps) {
  const host = useRef<HTMLDivElement>(null);
  const session = useTerminalSession(host, { screenReader, autoFocus });
  const helpId = useId();
  const { status } = session;
  const tabHelp = session.tabTrapped
    ? `Tab gửi vào shell (tự hoàn thành). ${TAB_TRAP_KEY} để Tab rời khỏi terminal.`
    : `Tab đang chuyển focus ra ngoài. ${TAB_TRAP_KEY} để Tab gửi lại vào shell.`;

  return (
    <div className={styles.frame}>
      <div className={styles.toolbar}>
        <p className={styles.status} role="status">
          <span className={cx(styles.dot, styles[status.kind])} aria-hidden="true" />
          <span>{STATUS_LABEL[status.kind]}</span>
          {status.kind === "ended" && <span className={styles.reason}>{status.message}</span>}
        </p>
        <div className={styles.actions}>
          <Checkbox checked={screenReader} onChange={onScreenReader}>
            Chế độ trình đọc màn hình
          </Checkbox>
          <Button
            variant="ghost"
            onClick={() => {
              session.clear();
              session.focus();
            }}
          >
            Xóa màn hình
          </Button>
          <Button variant={status.kind === "ended" ? "primary" : "secondary"} onClick={onRestart}>
            Phiên mới
          </Button>
        </div>
      </div>
      <div ref={host} className={styles.screen} role="group" aria-label="Terminal" aria-describedby={helpId} />
      <p id={helpId} className={styles.help} aria-live="polite">
        {tabHelp}
      </p>
    </div>
  );
}

/**
 * A real shell in the lab's `workspace/` folder (docs/05, "Terminal"). The shell lives as long as its
 * session component: leaving the page or starting a new session kills it and everything it started.
 */
export function LabTerminal() {
  const [generation, setGeneration] = useState(0);
  const [screenReader, setScreenReader] = useState(false);
  return (
    <TerminalSession
      key={generation}
      screenReader={screenReader}
      // The first shell opens with the page and must not steal focus; a new one was asked for.
      autoFocus={generation > 0}
      onScreenReader={setScreenReader}
      onRestart={() => {
        setGeneration((g) => g + 1);
      }}
    />
  );
}
