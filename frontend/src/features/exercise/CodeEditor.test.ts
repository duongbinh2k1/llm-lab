import { editorLanguage } from "./CodeEditor";

describe("editorLanguage", () => {
  it("picks the grammar from the file extension", () => {
    expect(editorLanguage("count.sh", "python")).toBe("shell");
    expect(editorLanguage("setup.bash", "cpp")).toBe("shell");
    expect(editorLanguage("run.py", "python")).toBe("python");
    expect(editorLanguage("kernel.cu", "cpp")).toBe("cpp");
    expect(editorLanguage("helper.c", "python")).toBe("cpp");
    expect(editorLanguage("matrix.HPP", "python")).toBe("cpp");
  });

  it("reads the extension from the file name, not from its folders", () => {
    expect(editorLanguage("src/v1.2/main.py", "cpp")).toBe("python");
    expect(editorLanguage("scripts.sh/Makefile", "python")).toBe("plaintext");
  });

  it("recognises shell start-up files by name", () => {
    expect(editorLanguage(".bashrc", "python")).toBe("shell");
    expect(editorLanguage("home/.profile", "cpp")).toBe("shell");
  });

  it("treats names without an extension, and other dotfiles, as plain text", () => {
    expect(editorLanguage("Makefile", "cpp")).toBe("plaintext");
    expect(editorLanguage("notes", "python")).toBe("plaintext");
    expect(editorLanguage(".gitignore", "python")).toBe("plaintext");
  });

  it("falls back to the runner for an unknown extension, then to plain text", () => {
    expect(editorLanguage("config.toml", "python")).toBe("python");
    expect(editorLanguage("kernel.inc", "cuda")).toBe("cpp");
    expect(editorLanguage("data.csv", "unknown")).toBe("plaintext");
    expect(editorLanguage("a.constructor", "toString")).toBe("plaintext");
  });
});
