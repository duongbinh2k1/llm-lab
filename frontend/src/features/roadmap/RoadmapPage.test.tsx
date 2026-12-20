import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { roadmap } from "@/test/fixtures";
import { renderAt, stubApi } from "@/test/render";

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("RoadmapPage", () => {
  it("lists every phase, linking only sections that have lessons", async () => {
    stubApi({ "GET /api/roadmap": roadmap });
    renderAt("/roadmap");

    expect(await screen.findByRole("heading", { name: "I. Core Foundations" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Numerical Computing" })).toHaveAttribute("href", "/modules/numerical-computing");
    expect(screen.queryByRole("link", { name: "Tooling & Environment" })).not.toBeInTheDocument();
    expect(screen.getByText(/4 mục, chia thành 2 phần\. 1 mục đã có bài/)).toBeInTheDocument();
  });

  it("filters by tag and keeps the filter in the URL", async () => {
    stubApi({ "GET /api/roadmap": roadmap });
    const router = renderAt("/roadmap");

    await userEvent.click(await screen.findByRole("button", { name: "Thực hành" }));

    expect(screen.getByRole("button", { name: "Thực hành" })).toHaveAttribute("aria-pressed", "true");
    expect(router.state.location.search).toBe("?tag=PRACTICE");
    expect(screen.getByText("RAG & Agents")).toBeInTheDocument();
    expect(screen.queryByText("Tooling & Environment")).not.toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "I. Core Foundations" })).not.toBeInTheDocument();
  });

  it("filters by status through the shared select", async () => {
    stubApi({ "GET /api/roadmap": roadmap });
    const router = renderAt("/roadmap");
    await userEvent.click(await screen.findByRole("combobox", { name: "Trạng thái" }));
    await userEvent.click(screen.getByRole("option", { name: "Đang học" }));
    expect(router.state.location.search).toBe("?status=in_progress");
    expect(screen.getByRole("link", { name: "Numerical Computing" })).toBeInTheDocument();
    expect(screen.queryByText("Tooling & Environment")).not.toBeInTheDocument();
  });

  it("reads the filter from the URL and says when nothing matches", async () => {
    stubApi({ "GET /api/roadmap": roadmap });
    renderAt("/roadmap?tag=OPTIONAL&status=done");
    expect(await screen.findByText("Không có mục nào khớp bộ lọc.")).toBeInTheDocument();
  });

  it("opens an outline section's syllabus", async () => {
    stubApi({ "GET /api/roadmap": roadmap });
    renderAt("/roadmap");
    const row = (await screen.findByText("Tooling & Environment")).closest("tr");
    if (!row) throw new Error("row not found");
    const toggle = within(row).getByRole("button", { name: /Đề cương/ });

    expect(toggle).toHaveAttribute("aria-expanded", "false");
    await userEvent.click(toggle);
    expect(toggle).toHaveAttribute("aria-expanded", "true");
    const detail = document.getElementById(toggle.getAttribute("aria-controls") ?? "");
    expect(detail).toBeVisible();
    expect(detail).toHaveTextContent("a project");
  });
});
