import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { lesson } from "@/test/fixtures";
import { renderAt, stubApi } from "@/test/render";

vi.mock("@/features/exercise/monacoSetup", () => import("@/test/monacoStub"));

const PATH = "/modules/numerical-computing/lessons/stable-softmax";
const API = `/api${PATH}`;

afterEach(() => {
  vi.unstubAllGlobals();
});

function stubLesson(extra: Record<string, object> = {}) {
  return stubApi({ [`GET ${API}`]: lesson, "GET /api/notes/numerical-computing/stable-softmax": { body: "" }, ...extra });
}

describe("LessonPage", () => {
  it("renders the theory with directives in place and the lesson's progress", async () => {
    stubLesson();
    renderAt(PATH);

    expect(await screen.findByRole("heading", { level: 1, name: "Softmax ổn định số" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Numerical Computing" })).toHaveAttribute("href", "/modules/numerical-computing");
    const progress = screen.getByRole("list", { name: "Tiến độ bài học" });
    expect(within(progress).getByText("Chưa đọc xong")).toBeInTheDocument();
    expect(within(progress).getByText("Câu hỏi 1 / 7")).toBeInTheDocument();

    const content = screen.getByRole("article", { name: "Nội dung bài học" });
    // The directive inside the fenced block is code, the one outside is a question card.
    expect(within(content).getByText(":::question single-q", { exact: false })).toBeInTheDocument();
    expect(within(content).getAllByRole("article").filter((a) => a.dataset.question === "single-q")).toHaveLength(1);
    expect(within(content).getByRole("note", { name: "Ghi chú" })).toHaveTextContent("bf16 có 8 bit mũ.");
    // `:::widget float-explorer {"format": "fp16"}` renders the real widget with its props.
    expect(within(content).getByRole("group", { name: /16 bit của FP16/ })).toBeInTheDocument();
    expect(content.querySelector("script")).toBeNull();
  });

  it("lists questions the theory never embeds under 'Luyện thêm'", async () => {
    stubLesson();
    renderAt(PATH);
    const more = await screen.findByRole("region", { name: "Luyện thêm" });
    expect(within(more).getAllByRole("article")).toHaveLength(6);
  });

  it("opens an exercise in the practice panel and closes it again", async () => {
    stubLesson();
    renderAt(PATH);
    const panel = await screen.findByRole("complementary", { name: "Khung thực hành" });
    expect(within(panel).getByRole("link", { name: "Vì sao softmax hỏng" })).toHaveAttribute("href", "#vì-sao-softmax-hỏng");

    await userEvent.click(screen.getByRole("button", { name: "Mở bài tập" }));
    const title = within(panel).getByRole("heading", { name: "Cài đặt softmax ổn định" });
    expect(title).toHaveFocus();
    expect(screen.getByRole("button", { name: "Đang mở ở khung thực hành" })).toBeInTheDocument();

    await userEvent.click(within(panel).getByRole("button", { name: "Đóng" }));
    expect(within(panel).queryByRole("heading", { name: "Cài đặt softmax ổn định" })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Mở bài tập" })).toHaveFocus();
  });

  it("marks the lesson read and refetches it", async () => {
    let read = false;
    const calls = stubApi({
      [`GET ${API}`]: () => ({ status: 200, body: { ...lesson, read } }),
      [`POST ${API}/read`]: () => {
        read = true;
        return { status: 204 };
      },
      "GET /api/notes/numerical-computing/stable-softmax": { body: "" },
    });
    renderAt(PATH);
    await userEvent.click(await screen.findByRole("button", { name: "Đánh dấu đã đọc" }));
    expect(await screen.findByText("Đã đọc xong bài này.")).toBeInTheDocument();
    expect(calls.filter((c) => c.key === `GET ${API}`).length).toBeGreaterThanOrEqual(2);
  });

  it("links to the next lesson", async () => {
    stubLesson();
    renderAt(PATH);
    const pager = await screen.findByRole("navigation", { name: "Bài trước và bài sau" });
    expect(within(pager).getByRole("link", { name: /Online softmax/ })).toHaveAttribute(
      "href",
      "/modules/numerical-computing/lessons/online-softmax",
    );
  });

  it("autosaves the note after typing pauses", async () => {
    const calls = stubLesson({ "PUT /api/notes/numerical-computing/stable-softmax": () => ({ status: 204 }) });
    renderAt(PATH);
    await userEvent.click(await screen.findByRole("button", { name: "Ghi chú" }));
    const area = await screen.findByRole("textbox", { name: "Nội dung ghi chú" });
    expect(area).toHaveFocus();
    await userEvent.type(area, "nhớ trừ max");
    expect(calls.some((c) => c.key.startsWith("PUT"))).toBe(false);
    await waitFor(
      () => {
        expect(calls.filter((c) => c.key.startsWith("PUT")).at(-1)?.body).toEqual({ body: "nhớ trừ max" });
      },
      { timeout: 2000 },
    );
    expect(await screen.findByText("Đã lưu")).toBeInTheDocument();
  });

  it("saves a pending note at once when the drawer closes", async () => {
    const calls = stubLesson({ "PUT /api/notes/numerical-computing/stable-softmax": () => ({ status: 204 }) });
    renderAt(PATH);
    await userEvent.click(await screen.findByRole("button", { name: "Ghi chú" }));
    await userEvent.type(await screen.findByRole("textbox", { name: "Nội dung ghi chú" }), "x");
    await userEvent.keyboard("{Escape}");
    await waitFor(() => {
      expect(calls.filter((c) => c.key.startsWith("PUT"))).toHaveLength(1);
    });
  });

  it("shows an error with retry when the lesson does not exist", async () => {
    stubApi({});
    renderAt(PATH);
    expect(await screen.findByRole("heading", { level: 1, name: "Không mở được bài học" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Thử lại/ })).toBeInTheDocument();
  });
});
