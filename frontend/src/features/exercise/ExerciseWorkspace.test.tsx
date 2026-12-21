import { act, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { ExerciseView } from "@/shared/api";
import { lesson } from "@/test/fixtures";
import { openFile, openLanguage, pressShortcut, typeInto } from "@/test/monacoStub";
import { renderWithClient, stubApi } from "@/test/render";
import { ExerciseWorkspace } from "./ExerciseWorkspace";

vi.mock("./monacoSetup", () => import("@/test/monacoStub"));

const BASE = "/api/modules/numerical-computing/lessons/stable-softmax/exercises/implement-softmax";
const DRAFT_KEY = "llm-lab:draft:numerical-computing/stable-softmax/implement-softmax";
function firstExercise(): ExerciseView {
  const [first] = lesson.exercises;
  if (!first) throw new Error("fixture lesson has no exercise");
  return first;
}
const exercise = firstExercise();

/** What the workspace's short live region says (the full output is rendered outside it). */
function announced(): string {
  const live = screen.getAllByRole("status").map((node) => node.textContent);
  return live.find((text) => /Mã thoát|Đạt|Chưa đạt|Không|Quá thời gian|Đang/.test(text)) ?? "";
}

const process = { returncode: 0, stdout: "[0.5 0.5]\n", stderr: "", duration_ms: 120, timed_out: false };
const failedCheck = {
  passed: false,
  attempts: 1,
  report: {
    passed: false,
    tests: [
      { name: "test_small", passed: true, message: "" },
      { name: "test_large", passed: false, message: "AssertionError: nan" },
    ],
    build_error: null,
    process,
  },
};

function show() {
  renderWithClient(<ExerciseWorkspace module="numerical-computing" lesson="stable-softmax" exercise={exercise} />);
  return screen.findByRole("tab", { name: "softmax.py" });
}

beforeEach(() => {
  localStorage.clear();
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("ExerciseWorkspace", () => {
  it("opens the entry file, lists read-only files, and runs only the editable files", async () => {
    const calls = stubApi({ [`POST ${BASE}/run`]: process });
    await show();
    expect(screen.getByRole("tab", { name: "helpers.py (chỉ đọc)" })).toBeInTheDocument();
    await waitFor(() => {
      expect(openFile()).toBe("/numerical-computing/stable-softmax/implement-softmax/softmax.py");
      expect(openLanguage()).toBe("python");
    });
    act(() => {
      typeInto("def softmax(x):\n    return x\n");
    });
    await userEvent.click(screen.getByRole("button", { name: "Chạy thử" }));

    expect(calls.at(-1)).toEqual({ key: `POST ${BASE}/run`, body: { files: { "softmax.py": "def softmax(x):\n    return x\n" } } });
    expect(await screen.findByText("[0.5 0.5]")).toBeInTheDocument();
    expect(announced()).toMatch(/^Mã thoát 0/);
  });

  it("checks with Ctrl+Shift+Enter and lists each hidden test", async () => {
    const calls = stubApi({ [`POST ${BASE}/check`]: failedCheck });
    await show();
    await waitFor(() => {
      expect(openFile()).not.toBeNull();
    });
    act(() => {
      pressShortcut("check");
    });
    await waitFor(() => {
      expect(announced()).toBe("Chưa đạt: 1 / 2 test");
    });
    expect(calls.at(-1)?.key).toBe(`POST ${BASE}/check`);
    expect(screen.getByText("AssertionError: nan")).toBeInTheDocument();
    expect(screen.getByText("test_small")).toBeInTheDocument();
  });

  it("keeps the draft across reloads and resets it to the starter on confirmation", async () => {
    stubApi({});
    await show();
    await waitFor(() => {
      expect(openFile()).not.toBeNull();
    });
    act(() => {
      typeInto("draft");
    });
    expect(JSON.parse(localStorage.getItem(DRAFT_KEY) ?? "{}")).toEqual({ "softmax.py": "draft" });

    await userEvent.click(screen.getByRole("button", { name: "Đặt lại về starter" }));
    await userEvent.click(screen.getByRole("button", { name: "Đặt lại" }));
    expect(localStorage.getItem(DRAFT_KEY)).toBeNull();
    expect(screen.getByRole("button", { name: "Đặt lại về starter" })).toBeDisabled();
  });

  it("ignores a corrupt or foreign draft", async () => {
    localStorage.setItem(DRAFT_KEY, JSON.stringify({ "softmax.py": 42, "evil.py": "x" }));
    const calls = stubApi({ [`POST ${BASE}/run`]: process });
    await show();
    await userEvent.click(screen.getByRole("button", { name: "Chạy thử" }));
    expect(calls.at(-1)?.body).toEqual({ files: { "softmax.py": "def softmax(x):\n    pass\n" } });
  });

  it("reveals hints one at a time, and the solution only after confirming", async () => {
    const calls = stubApi({
      [`GET ${BASE}/hints/0`]: { hint: "Trừ max trước." },
      [`GET ${BASE}/solution`]: { files: { "softmax.py": "def softmax(x): ..." } },
    });
    await show();
    await userEvent.click(screen.getByRole("button", { name: "Xem gợi ý (1/2)" }));
    expect(await screen.findByText("Trừ max trước.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Gợi ý tiếp (2/2)" })).toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: "Xem lời giải" }));
    expect(calls.some((c) => c.key.endsWith("/solution"))).toBe(false);
    const confirm = screen.getByRole("group", { name: "Xác nhận xem lời giải" });
    await userEvent.click(within(confirm).getByRole("button", { name: "Xem lời giải" }));
    // Matched on the whole <code> text: once Shiki highlights it, the code is split into token spans.
    expect(await screen.findByText((_, node) => node?.tagName === "CODE" && node.textContent.trim() === "def softmax(x): ...")).toBeInTheDocument();
  });

  it("shows a build error and a run failure", async () => {
    stubApi({
      [`POST ${BASE}/check`]: { ...failedCheck, report: { passed: false, tests: [], build_error: "main.cpp:1: error", process: null } },
    });
    await show();
    await userEvent.click(screen.getByRole("button", { name: "Kiểm tra" }));
    await waitFor(() => {
      expect(announced()).toBe("Không biên dịch được");
    });
    expect(screen.getByText("main.cpp:1: error")).toBeInTheDocument();
  });
});
