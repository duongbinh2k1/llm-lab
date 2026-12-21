import { useId, useState } from "react";
import { useSearchParams } from "react-router";
import { Scratchpad } from "@/features/scratch";
import { SystemPanel } from "@/features/system";
import { LabTerminal } from "@/features/terminal";
import { Page, Tabs, tabPanelProps } from "@/shared/ui";
import styles from "./Lab.module.css";

type Tool = "terminal" | "scratch";

const TOOLS = [
  { value: "terminal", label: "Terminal" },
  { value: "scratch", label: "Scratchpad" },
] as const satisfies readonly { value: Tool; label: string }[];

function toolOf(param: string | null): Tool {
  return param === "scratch" ? "scratch" : "terminal";
}

/**
 * Free practice: a real shell, a scratchpad and the machine's capabilities (docs/06, `/lab`).
 * A tool stays mounted once opened, so switching tabs never kills the shell or loses its scrollback.
 */
export function LabPage() {
  const [params, setParams] = useSearchParams();
  const tool = toolOf(params.get("tool"));
  const tabsId = useId();
  // Each tool mounts the first time it is shown (xterm must measure a visible element; the scratchpad
  // pulls in Monaco), then stays mounted while hidden.
  const [opened, setOpened] = useState<ReadonlySet<Tool>>(() => new Set([tool]));
  if (!opened.has(tool)) setOpened(new Set([...opened, tool]));

  return (
    <Page
      title="Lab"
      wide
      lead="Shell thật trong container, mở ở thư mục workspace/. Scratchpad chạy nhanh một đoạn Python hoặc C++; không gì ở đây tính vào tiến độ."
    >
      <div className={styles.layout}>
        <div className={styles.main}>
          <Tabs
            label="Công cụ"
            idBase={tabsId}
            value={tool}
            items={TOOLS}
            onChange={(next) => {
              setParams(next === "terminal" ? {} : { tool: next }, { replace: true });
            }}
          />
          <div {...tabPanelProps(tabsId, "terminal")} tabIndex={-1} hidden={tool !== "terminal"} className={styles.panel}>
            {opened.has("terminal") && <LabTerminal />}
          </div>
          <div {...tabPanelProps(tabsId, "scratch")} tabIndex={-1} hidden={tool !== "scratch"} className={styles.panel}>
            {opened.has("scratch") && <Scratchpad />}
          </div>
        </div>
        <aside className={styles.side} aria-label="Thông tin máy">
          <SystemPanel />
        </aside>
      </div>
    </Page>
  );
}
