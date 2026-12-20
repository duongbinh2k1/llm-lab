import js from "@eslint/js";
import reactHooks from "eslint-plugin-react-hooks";
import globals from "globals";
import tseslint from "typescript-eslint";

// Feature boundaries (docs/06-frontend.md): shared never imports features, and a feature is used only via its index.ts.
const featureDeepImport = {
  group: ["@/features/*/*"],
  message: "Import a feature only through its index.ts (\"@/features/<name>\").",
};

export default tseslint.config(
  { ignores: ["dist", "src/shared/api/schema.gen.ts"] },
  {
    files: ["**/*.{ts,tsx}"],
    extends: [js.configs.recommended, ...tseslint.configs.strictTypeChecked],
    languageOptions: {
      globals: globals.browser,
      parserOptions: { projectService: true, tsconfigRootDir: import.meta.dirname },
    },
    plugins: { "react-hooks": reactHooks },
    rules: {
      ...reactHooks.configs.recommended.rules,
      "@typescript-eslint/no-explicit-any": "error",
      "@typescript-eslint/restrict-template-expressions": ["error", { allowNumber: true }],
      "no-restricted-imports": ["error", { patterns: [featureDeepImport, { group: ["../*/**", "../../*"], message: "Use the @/ alias." }] }],
    },
  },
  {
    // Controls come from shared/ui only: a raw element would bring the browser's default look (docs/06, "Design system").
    files: ["src/features/**/*.tsx", "src/app/**/*.tsx"],
    ignores: ["**/*.test.tsx"],
    rules: {
      "no-restricted-syntax": [
        "error",
        {
          selector: "JSXOpeningElement[name.name=/^(input|select|option|textarea|button)$/]",
          message: "Use the shared control from @/shared/ui (Button, Checkbox, Select, SegmentedControl, TextInput, DisclosureButton).",
        },
      ],
    },
  },
  {
    files: ["src/shared/**/*.{ts,tsx}"],
    rules: {
      "no-restricted-imports": ["error", { patterns: [{ group: ["@/features/*", "@/app/*"], message: "shared must not depend on features or app." }] }],
    },
  },
  { files: ["*.config.{js,ts}"], extends: [tseslint.configs.disableTypeChecked], languageOptions: { globals: globals.node } },
);
