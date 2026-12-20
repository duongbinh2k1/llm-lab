import { fileURLToPath } from "node:url";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// The backend serves the built app on one origin. In dev, Vite proxies the API so the browser still sees one origin;
// start the backend with LAB_ALLOWED_ORIGINS=http://localhost:5173 (docs/06-frontend.md).
const BACKEND = "http://127.0.0.1:8000";
const MONACO_ESM = fileURLToPath(new URL("./node_modules/monaco-editor/esm/vs/", import.meta.url));

export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: [
      { find: "@", replacement: fileURLToPath(new URL("./src", import.meta.url)) },
      // monaco-editor's export map turns every subpath into `*.js`; its stylesheets need their real path.
      {
        find: /^monaco-editor\/(.+\.css)$/,
        replacement: `${MONACO_ESM}$1`,
      },
    ],
  },
  server: {
    host: "localhost",
    port: 5173,
    strictPort: true,
    proxy: { "/api": { target: BACKEND, ws: true } },
  },
  build: { outDir: "dist", sourcemap: true },
  test: {
    environment: "jsdom",
    globals: true,
    setupFiles: ["./src/test/setup.ts"],
    // Design tokens are real in tests (the editor theme reads them); other stylesheets are skipped.
    css: { include: [/tokens\.css$/], modules: { classNameStrategy: "non-scoped" } },
  },
});
