// The ESM entry used by monacoSetup.ts has no .d.ts of its own; it is the same API as the package root.
declare module "monaco-editor/editor/editor.api.js" {
  export * from "monaco-editor";
}
