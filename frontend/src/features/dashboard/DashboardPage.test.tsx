import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { dashboard, module, roadmap } from "@/test/fixtures";
import { renderAt, stubApi } from "@/test/render";

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("DashboardPage", () => {
  it("shows the lesson to resume with real progress", async () => {
    stubApi({
      "GET /api/dashboard": dashboard,
      "GET /api/modules/numerical-computing": module,
      "GET /api/roadmap": roadmap,
    });
    renderAt("/");

    expect(await screen.findByRole("heading", { level: 1, name: "Softmax ổn định số" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Tiếp tục bài học/ })).toHaveAttribute(
      "href",
      "/modules/numerical-computing/lessons/stable-softmax",
    );
    expect(await screen.findByText(/Bạn đã xong 4 trên 12 mục/)).toBeInTheDocument();
    expect(screen.getByRole("progressbar", { name: "Tiến độ cả khóa" })).toHaveAttribute("aria-valuenow", "33");
    expect(await screen.findByRole("row", { name: /I\. Core Foundations/ })).toHaveTextContent("4 / 12 mục");
    expect(screen.getByText("T2 21/12: 5 lần")).toBeInTheDocument();
  });

  it("saves a milestone and refreshes progress", async () => {
    let done = false;
    const calls = stubApi({
      "GET /api/dashboard": () => ({ status: 200, body: { ...dashboard, milestones: { done: done ? 2 : 1, total: 2, percent: 0 } } }),
      "GET /api/modules/numerical-computing": () => ({
        status: 200,
        body: { ...module, milestones: module.milestones.map((m) => (m.index === 1 ? { ...m, done } : m)) },
      }),
      "GET /api/roadmap": roadmap,
      "PUT /api/modules/numerical-computing/milestones/1": () => {
        done = true;
        return { status: 204 };
      },
    });
    renderAt("/");

    const box = await screen.findByRole("checkbox", { name: "Tự viết online softmax." });
    expect(box).not.toBeChecked();
    await userEvent.click(box);

    await waitFor(() => {
      expect(screen.getByRole("checkbox", { name: "Tự viết online softmax." })).toBeChecked();
    });
    expect(calls.find((c) => c.key.startsWith("PUT"))?.body).toEqual({ done: true });
    const summary = screen.getByRole("region", { name: "Tiến độ" });
    await waitFor(() => {
      expect(within(summary).getByText("2 / 2")).toBeInTheDocument();
    });
  });

  it("points to the roadmap when there is nothing to learn yet", async () => {
    stubApi({
      "GET /api/dashboard": { ...dashboard, resume: null, next_up: null, progress: { done: 0, total: 0, percent: 0 } },
      "GET /api/roadmap": roadmap,
    });
    renderAt("/");
    expect(await screen.findByRole("heading", { name: "Chưa có bài nào để học" })).toBeInTheDocument();
  });

  it("explains a failure and can retry", async () => {
    stubApi({ "GET /api/dashboard": () => ({ status: 500, body: { detail: "content broken" } }) });
    renderAt("/");
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Máy chủ báo lỗi (500)");
    expect(alert).toHaveTextContent("content broken");
    expect(within(alert).getByRole("button", { name: "Thử lại" })).toBeInTheDocument();
  });
});
