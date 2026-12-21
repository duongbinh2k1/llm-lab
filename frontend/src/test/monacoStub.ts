/**
 * A stand-in for monacoSetup in tests: jsdom cannot run Monaco. It keeps one model per uri and lets tests
 * type into the editor through `typeInto`, which fires the content listener like a keystroke would.
 */
type Listener = () => void;

class Model {
  constructor(
    private value: string,
    public languageId: string,
    readonly uri: { path: string },
  ) {}
  getLanguageId() {
    return this.languageId;
  }
  getValue() {
    return this.value;
  }
  setValue(value: string) {
    this.value = value;
  }
  getFullModelRange() {
    return {};
  }
  pushEditOperations(_: unknown, edits: { text: string }[]) {
    this.value = edits[0]?.text ?? this.value;
  }
  dispose() {
    models.delete(this.uri.path);
  }
}

const models = new Map<string, Model>();
let current: { model: Model | null; listeners: Listener[]; commands: Map<number, () => void> } | null = null;

export const monaco = {
  KeyMod: { CtrlCmd: 1 << 11, Shift: 1 << 10 },
  KeyCode: { Enter: 3 },
  Uri: { from: ({ path }: { path: string }) => ({ path }) },
  editor: {
    defineTheme: () => undefined,
    getModel: (uri: { path: string }) => models.get(uri.path) ?? null,
    getModels: () => [...models.values()],
    createModel: (value: string, language: string, uri: { path: string }) => {
      const model = new Model(value, language, uri);
      models.set(uri.path, model);
      return model;
    },
    setModelLanguage: (model: Model, language: string) => {
      model.languageId = language;
    },
    create: () => {
      current = { model: null, listeners: [], commands: new Map() };
      const state = current;
      return {
        getModel: () => state.model,
        setModel: (model: Model) => {
          state.model = model;
        },
        onDidChangeModelContent: (listener: Listener) => {
          state.listeners.push(listener);
        },
        addCommand: (keybinding: number, run: () => void) => {
          state.commands.set(keybinding, run);
        },
        updateOptions: () => undefined,
        dispose: () => {
          if (current === state) current = null;
        },
      };
    },
  },
};

/** Replace the open file's text, as if the learner typed it. */
export function typeInto(text: string) {
  if (!current?.model) throw new Error("no editor open");
  current.model.setValue(text);
  for (const listener of current.listeners) listener();
}

/** Press a registered shortcut: "run" (Ctrl+Enter) or "check" (Ctrl+Shift+Enter). */
export function pressShortcut(which: "run" | "check") {
  const key = which === "run" ? monaco.KeyMod.CtrlCmd | monaco.KeyCode.Enter : monaco.KeyMod.CtrlCmd | monaco.KeyMod.Shift | monaco.KeyCode.Enter;
  current?.commands.get(key)?.();
}

export function openFile(): string | null {
  return current?.model?.uri.path ?? null;
}

/** The grammar of the open file. */
export function openLanguage(): string | null {
  return current?.model?.getLanguageId() ?? null;
}
