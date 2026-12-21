/** Scratchpad languages: each is a backend runner with a scratch entry file (services/exercises.py). */

export type ScratchLanguage = "python" | "cpp";

type LanguageSpec = { label: string; file: string; starter: string };

export const LANGUAGES: Readonly<Record<ScratchLanguage, LanguageSpec>> = {
  python: {
    label: "Python",
    file: "main.py",
    starter: 'import numpy as np\n\nx = np.arange(6, dtype=np.float32).reshape(2, 3)\nprint(x @ x.T)\n',
  },
  cpp: {
    label: "C++",
    file: "main.cpp",
    starter:
      '#include <iostream>\n#include <vector>\n\nint main() {\n    std::vector<float> x{1, 2, 3};\n    float sum = 0;\n    for (float v : x) sum += v * v;\n    std::cout << sum << "\\n";\n}\n',
  },
};

export const LANGUAGE_ORDER: readonly ScratchLanguage[] = ["python", "cpp"];

export function isScratchLanguage(value: unknown): value is ScratchLanguage {
  return typeof value === "string" && Object.hasOwn(LANGUAGES, value);
}
