import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { module } from "@/test/fixtures";
import { renderAt, stubApi } from "@/test/render";

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("ModulePage", () => {
  it("shows the module, its lessons and a link to continue", async () => {
    stubApi({ "GET /api/modules/numerical-computing": module });
    renderAt("/modules/numerical-computing");
    expect(await screen.findByRole("heading", { level: 1, name: "Numerical Computing" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Học tiếp: Softmax ổn định số" })).toHaveAttribute(
      "href",
      "/modules/numerical-computing/lessons/stable-softmax",
    );
    const lessons = screen.getByRole("region", { name: "Bài học" });
    expect(within(lessons).getByText("Vì sao softmax trả NaN.")).toBeInTheDocument();
  });

  it("offers a review once every lesson is done", async () => {
    const done = { ...module, lessons: module.lessons.map((l) => ({ ...l, status: "done" as const })) };
    stubApi({ "GET /api/modules/numerical-computing": done });
    renderAt("/modules/numerical-computing");
    expect(await screen.findByRole("link", { name: "Ôn lại: Softmax ổn định số" })).toBeInTheDocument();
  });

  it("ticks a milestone", async () => {
    const calls = stubApi({
      "GET /api/modules/numerical-computing": module,
      "PUT /api/modules/numerical-computing/milestones/1": () => ({ status: 204 }),
    });
    renderAt("/modules/numerical-computing");
    await userEvent.click(await screen.findByRole("checkbox", { name: "Tự viết online softmax." }));
    expect(calls.find((c) => c.key.startsWith("PUT"))?.body).toEqual({ done: true });
  });
});
