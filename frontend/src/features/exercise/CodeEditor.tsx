import { useEffect, useLayoutEffect, useRef, useState } from "react";
import type * as Monaco from "monaco-editor";
import { cx } from "@/shared/lib/cx";
import { defineEditorTheme, EDITOR_THEME } from "./editorTheme";
import styles from "./Exercise.module.css";

type Props = {
  /** Distinguishes models of different exercises that share file names. */
  scope: string;
  files: Readonly<Record<string, string>>;
  active: string;
  language: string;
  label: string;
  readOnly?: boolean;
  onChange: (file: string, code: string) => void;
  onRun: () => void;
  /** Ctrl/Cmd+Shift+Enter; left out where there is nothing to check (the scratchpad). */
  onCheck?: () => void;
};

type Loaded = { monaco: typeof Monaco; editor: Monaco.editor.IStandaloneCodeEditor };

/** Monaco is heavy, so it loads with the first exercise opened, not with the lesson. */
const loadMonaco = () => import("./monacoSetup").then((m) => m.monaco);

function modelUri(monaco: typeof Monaco, scope: string, file: string): Monaco.Uri {
  return monaco.Uri.from({ scheme: "inmemory", path: `/${scope}/${file}` });
}

/**
 * The code editor: one Monaco model per file, kept across tab switches so undo history survives.
 * Ctrl/Cmd+Enter runs, Ctrl/Cmd+Shift+Enter checks (docs/06).
 * Monaco itself is shared: the scratchpad uses this same component.
 */
export function CodeEditor(props: Props) {
  const { scope, files, active, language, label, readOnly = false } = props;
  const host = useRef<HTMLDivElement>(null);
  const loaded = useRef<Loaded | null>(null);
  const latest = useRef(props);
  useLayoutEffect(() => {
    latest.current = props;
  });
  const [state, setState] = useState<"loading" | "ready" | "failed">("loading");
  const [failure, setFailure] = useState("");

  // Create the editor once per scope; dispose it and its models on leave.
  useEffect(() => {
    let alive = true;
    loadMonaco()
      .then((monaco) => {
        if (!alive || !host.current) return;
        defineEditorTheme(monaco);
        const editor = monaco.editor.create(host.current, {
          theme: EDITOR_THEME,
          automaticLayout: true,
          minimap: { enabled: false },
          fontFamily: getComputedStyle(document.documentElement).getPropertyValue("--font-mono"),
          fontSize: 13,
          lineHeight: 20,
          scrollBeyondLastLine: false,
          renderLineHighlight: "line",
          tabSize: 4,
          insertSpaces: true,
          padding: { top: 12, bottom: 12 },
          ariaLabel: latest.current.label,
          readOnly: latest.current.readOnly ?? false,
        });
        const prefix = `/${scope}/`;
        editor.onDidChangeModelContent(() => {
          const model = editor.getModel();
          // The whole path after the scope: an editable file may live in a sub-folder (src/main.cpp).
          if (model?.uri.path.startsWith(prefix)) latest.current.onChange(model.uri.path.slice(prefix.length), model.getValue());
        });
        const { KeyMod, KeyCode } = monaco;
        editor.addCommand(KeyMod.CtrlCmd | KeyCode.Enter, () => {
          latest.current.onRun();
        });
        editor.addCommand(KeyMod.CtrlCmd | KeyMod.Shift | KeyCode.Enter, () => {
          latest.current.onCheck?.();
        });
        loaded.current = { monaco, editor };
        setState("ready");
      })
      .catch((error: unknown) => {
        console.error("code editor failed to start", error);
        if (!alive) return;
        setFailure(error instanceof Error ? error.message : String(error));
        setState("failed");
      });
    return () => {
      alive = false;
      const current = loaded.current;
      loaded.current = null;
      if (!current) return;
      current.editor.dispose();
      for (const model of current.monaco.editor.getModels()) {
        if (model.uri.path.startsWith(`/${scope}/`)) model.dispose();
      }
    };
  }, [scope]);

  // Point the editor at the active file, creating its model on first view; push external edits (reset, solution).
  useEffect(() => {
    const current = loaded.current;
    if (state !== "ready" || !current) return;
    const { monaco, editor } = current;
    const uri = modelUri(monaco, scope, active);
    const code = files[active] ?? "";
    let model = monaco.editor.getModel(uri);
    if (!model) model = monaco.editor.createModel(code, language, uri);
    else if (model.getValue() !== code) model.pushEditOperations([], [{ range: model.getFullModelRange(), text: code }], () => null);
    if (editor.getModel() !== model) editor.setModel(model);
  }, [state, scope, active, files, language]);

  useEffect(() => {
    loaded.current?.editor.updateOptions({ readOnly, ariaLabel: label });
  }, [readOnly, label, state]);

  return (
    <div className={styles.editorFrame}>
      <div ref={host} className={cx(styles.editor, state !== "ready" && styles.editorHidden)} />
      {state === "loading" && <p className={styles.editorNote}>Đang tải trình soạn thảo…</p>}
      {state === "failed" && (
        <p className={styles.editorNote} role="alert">
          Không tải được trình soạn thảo ({failure}). Hãy tải lại trang.
        </p>
      )}
    </div>
  );
}

/** Editor grammar per runner (backend execution registry); unknown runners edit as plain text. */
const LANGUAGE_BY_RUNNER: Readonly<Record<string, string>> = { python: "python", cpp: "cpp" };

export function editorLanguage(runner: string): string {
  return (Object.hasOwn(LANGUAGE_BY_RUNNER, runner) ? LANGUAGE_BY_RUNNER[runner] : undefined) ?? "plaintext";
}
