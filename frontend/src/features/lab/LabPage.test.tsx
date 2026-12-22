import { screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { renderAt, stubApi } from "@/test/render";

// xterm.js needs a real layout engine; the terminal itself is exercised in the browser (docs/10).
vi.mock("@/features/terminal", () => ({ LabTerminal: () => <p>terminal-stub</p> }));
vi.mock("@/features/exercise/monacoSetup", () => import("@/test/monacoStub"));

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("LabPage", () => {
  it("opens on the terminal and keeps it mounted while the scratchpad is shown", async () => {
    stubApi({ "GET /api/system": { python: "3.12", platform: "Linux", cpu_count: 8, cpu_limit: null, memory_total_mb: 16384, memory_limit_mb: null, gpus: [], torch: null, torch_cuda: null, tools: {} } });
    const router = renderAt("/lab");
    expect(await screen.findByRole("heading", { name: "Lab", level: 1 })).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "Terminal" })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByText("terminal-stub")).toBeVisible();
    expect(await screen.findByRole("complementary", { name: "Thông tin máy" })).toBeInTheDocument();

    await userEvent.click(screen.getByRole("tab", { name: "Scratchpad" }));
    expect(router.state.location.search).toBe("?tool=scratch");
    expect(screen.getByText("terminal-stub")).not.toBeVisible();
    expect(screen.getByRole("button", { name: "Chạy" })).toBeVisible();
  });

  it("opens the scratchpad straight from the URL, and starts the terminal only once it is shown", async () => {
    stubApi({});
    renderAt("/lab?tool=scratch");
    expect(await screen.findByRole("tab", { name: "Scratchpad" })).toHaveAttribute("aria-selected", "true");
    expect(screen.queryByText("terminal-stub")).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole("tab", { name: "Terminal" }));
    expect(screen.getByText("terminal-stub")).toBeVisible();
  });
});
