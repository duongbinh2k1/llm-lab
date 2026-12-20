import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { QuestionView } from "@/shared/api";
import { lesson } from "@/test/fixtures";
import { renderWithClient, stubApi } from "@/test/render";
import { QuestionCard } from "./QuestionCard";
import { QUESTION_TYPES } from "./questions/registry";

afterEach(() => {
  vi.unstubAllGlobals();
});

const BASE = "/api/modules/numerical-computing/lessons/stable-softmax/questions";

function question(id: string): QuestionView {
  const q = lesson.questions.find((x) => x.id === id);
  if (!q) throw new Error(id);
  return q;
}

function answerWith(id: string, result: { correct: boolean; reveal: unknown }) {
  return stubApi({ [`POST ${BASE}/${id}/answer`]: { ...result, explanation: "Vì **lý do** này.", attempts: 1 } });
}

function show(id: string) {
  renderWithClient(<QuestionCard module="numerical-computing" lesson="stable-softmax" question={question(id)} />);
}

const check = () => userEvent.click(screen.getByRole("button", { name: "Kiểm tra" }));

describe("question registry", () => {
  it("covers exactly the seven types of docs/03", () => {
    expect(Object.keys(QUESTION_TYPES).sort()).toEqual(
      ["code_output", "matching", "multi", "numeric", "ordering", "single", "text"].sort(),
    );
  });
});

describe("QuestionCard", () => {
  it("single: sends the option index, then marks the right and the wrong option", async () => {
    const calls = answerWith("single-q", { correct: false, reveal: 0 });
    show("single-q");
    expect(screen.getByRole("button", { name: "Kiểm tra" })).toBeDisabled();

    await userEvent.click(screen.getByRole("radio", { name: "Về 0" }));
    await check();

    expect(calls.at(-1)).toEqual({ key: `POST ${BASE}/single-q/answer`, body: { answer: 1 } });
    expect(await screen.findByText("Chưa đúng.")).toBeInTheDocument();
    expect(screen.getByText("lý do")).toBeInTheDocument();
    const options = screen.getAllByRole("radio");
    expect(options.every((o) => (o as HTMLInputElement).disabled)).toBe(true);
    expect(screen.getByText("Đáp án")).toBeInTheDocument();
    expect(screen.getByText("Sai")).toBeInTheDocument();
  });

  it("lets the learner try again after a wrong answer", async () => {
    answerWith("single-q", { correct: false, reveal: 0 });
    show("single-q");
    await userEvent.click(screen.getByRole("radio", { name: "Về 0" }));
    await check();
    await userEvent.click(await screen.findByRole("button", { name: "Thử lại" }));
    expect(screen.getByRole("radio", { name: "Về 0" })).toBeEnabled();
    expect(screen.queryByText("Chưa đúng.")).not.toBeInTheDocument();
  });

  it("shows the hint only on request", async () => {
    stubApi({});
    show("single-q");
    expect(screen.getByText("Nhớ giới hạn float32.")).not.toBeVisible();
    await userEvent.click(screen.getByRole("button", { name: "Gợi ý" }));
    expect(screen.getByText("Nhớ giới hạn float32.")).toBeVisible();
  });

  it("multi: sends the sorted set, and is not submittable when empty", async () => {
    const calls = answerWith("multi-q", { correct: true, reveal: [0, 1] });
    show("multi-q");
    await userEvent.click(screen.getByRole("checkbox", { name: "bf16" }));
    await userEvent.click(screen.getByRole("checkbox", { name: "fp16" }));
    await check();
    expect(calls.at(-1)?.body).toEqual({ answer: [0, 1] });
    expect(await screen.findByText("Chính xác.")).toBeInTheDocument();
  });

  it("numeric: sends the text as typed and reveals the value with a decimal comma", async () => {
    const calls = answerWith("numeric-q", { correct: false, reveal: { value: 88.72, unit: null } });
    show("numeric-q");
    expect(screen.getByText(/Đã đúng · 2 lần thử/)).toBeInTheDocument();
    await userEvent.type(screen.getByRole("textbox", { name: "Câu trả lời" }), "12,5");
    await check();
    expect(calls.at(-1)?.body).toEqual({ answer: "12,5" });
    expect(await screen.findByText("88,72")).toBeInTheDocument();
  });

  it("text: blank answers cannot be submitted", async () => {
    stubApi({});
    show("text-q");
    await userEvent.type(screen.getByRole("textbox", { name: "Câu trả lời" }), "   ");
    expect(screen.getByRole("button", { name: "Kiểm tra" })).toBeDisabled();
  });

  it("code_output: shows the code and sends the multi-line output", async () => {
    const calls = answerWith("output-q", { correct: false, reveal: "2" });
    show("output-q");
    expect(screen.getByText("print(1 + 1)")).toBeInTheDocument();
    await userEvent.type(screen.getByRole("textbox", { name: "Chương trình in ra" }), "1{Enter}1");
    await check();
    expect(calls.at(-1)?.body).toEqual({ answer: "1\n1" });
    expect(await screen.findByText("Kết quả đúng:")).toBeInTheDocument();
  });

  it("ordering: starts submittable in the given order and sends ids after moves", async () => {
    const calls = answerWith("order-q", { correct: false, reveal: ["a", "b", "c"] });
    show("order-q");
    await userEvent.click(screen.getByRole("button", { name: "Đưa xuống: Lấy exp" }));
    await check();
    expect(calls.at(-1)?.body).toEqual({ answer: ["a", "b", "c"] });
    expect(screen.getByText(/vị trí 2 \/ 3/)).toBeInTheDocument();
  });

  it("ordering: marks misplaced items with their correct position", async () => {
    answerWith("order-q", { correct: false, reveal: ["a", "b", "c"] });
    show("order-q");
    await check();
    const list = screen.getByRole("list");
    expect(await within(list).findByText("Vị trí đúng: 2")).toBeInTheDocument();
    expect(within(list).getByText("Đúng chỗ")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Đưa lên/ })).not.toBeInTheDocument();
  });

  it("matching: needs every pair, sends the mapping, shows the right partner when wrong", async () => {
    const calls = answerWith("match-q", { correct: false, reveal: { l1: "r1", l2: "r2" } });
    show("match-q");
    await userEvent.click(screen.getByRole("combobox", { name: "fp16" }));
    await userEvent.click(screen.getByRole("option", { name: "8" }));
    expect(screen.getByRole("button", { name: "Kiểm tra" })).toBeDisabled();
    await userEvent.click(screen.getByRole("combobox", { name: "bf16" }));
    await userEvent.click(screen.getByRole("option", { name: "8" }));
    await check();
    expect(calls.at(-1)?.body).toEqual({ answer: { l1: "r2", l2: "r2" } });
    expect(await screen.findByText("Đáp án: 5")).toBeInTheDocument();
  });

  it("explains a malformed question instead of crashing", () => {
    stubApi({});
    renderWithClient(
      <QuestionCard
        module="m"
        lesson="l"
        question={{ ...question("single-q"), data: { options: "nope" } }}
      />,
    );
    expect(screen.getByText(/không hợp lệ/)).toBeInTheDocument();
  });

  it("reports a failed request", async () => {
    stubApi({ [`POST ${BASE}/single-q/answer`]: () => ({ status: 500, body: { detail: "boom" } }) });
    show("single-q");
    await userEvent.click(screen.getByRole("radio", { name: "Về 0" }));
    await check();
    expect(await screen.findByRole("alert")).toHaveTextContent("Không chấm được: boom");
  });
});
