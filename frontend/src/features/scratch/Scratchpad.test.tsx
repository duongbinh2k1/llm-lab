import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { openFile, pressShortcut, typeInto } from "@/test/monacoStub";
import { renderWithClient, stubApi } from "@/test/render";
import { LANGUAGES } from "./languages";
import { Scratchpad } from "./Scratchpad";

vi.mock("@/features/exercise/monacoSetup", () => import("@/test/monacoStub"));

const RUN = "POST /api/scratch/run";
const ok = { returncode: 0, stdout: "14\n", stderr: "", duration_ms: 40, timed_out: false };

async function show() {
  renderWithClient(<Scratchpad />);
  await waitFor(() => {
    expect(openFile()).not.toBeNull();
  });
}

beforeEach(() => {
  localStorage.clear();
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("Scratchpad", () => {
  it("runs the starter in Python by default and shows the output", async () => {
    const calls = stubApi({ [RUN]: ok });
    await show();
    expect(openFile()).toBe("/scratch/main.py");
    await userEvent.click(screen.getByRole("button", { name: "Chạy" }));
    expect(await screen.findByText("14")).toBeInTheDocument();
    expect(calls).toEqual([{ key: RUN, body: { language: "python", code: LANGUAGES.python.starter } }]);
    expect(screen.getByRole("status")).toHaveTextContent("mã thoát 0");
  });

  it("keeps code per language across a reload, and Ctrl+Enter runs the current one", async () => {
    const calls = stubApi({ [RUN]: ok });
    await show();
    typeInto("print(1)\n");
    await userEvent.click(screen.getByRole("button", { name: "C++" }));
    await waitFor(() => {
      expect(openFile()).toBe("/scratch/main.cpp");
    });
    pressShortcut("run");
    await screen.findByText("14");
    expect(calls[0]?.body).toEqual({ language: "cpp", code: LANGUAGES.cpp.starter });
    expect(JSON.parse(localStorage.getItem("llm-lab:scratch:code") ?? "{}")).toMatchObject({ python: "print(1)\n" });
    expect(localStorage.getItem("llm-lab:scratch:language")).toBe('"cpp"');
  });

  it("restores the last language and its code after a reload", async () => {
    localStorage.setItem("llm-lab:scratch:language", '"cpp"');
    localStorage.setItem("llm-lab:scratch:code", JSON.stringify({ cpp: "int main() {}\n", python: 42 }));
    const calls = stubApi({ [RUN]: ok });
    await show();
    expect(openFile()).toBe("/scratch/main.cpp");
    await userEvent.click(screen.getByRole("button", { name: "Chạy" }));
    await screen.findByText("14");
    expect(calls[0]?.body).toEqual({ language: "cpp", code: "int main() {}\n" });
    await userEvent.click(screen.getByRole("button", { name: "Python" }));
    expect(screen.getByRole("button", { name: "Về mã mẫu" })).toBeDisabled(); // corrupt entry -> starter
  });

  it("resets the current language to its starter", async () => {
    stubApi({});
    await show();
    const reset = screen.getByRole("button", { name: "Về mã mẫu" });
    expect(reset).toBeDisabled();
    typeInto("x = 1\n");
    await waitFor(() => {
      expect(reset).toBeEnabled();
    });
    await userEvent.click(reset);
    expect(reset).toBeDisabled();
  });

  it("reports a failed request", async () => {
    stubApi({ [RUN]: () => ({ status: 422, body: { detail: "unsupported language" } }) });
    await show();
    await userEvent.click(screen.getByRole("button", { name: "Chạy" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("unsupported language");
  });
});
