import { act, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { GPU_STATS_INTERVAL_MS, type GpuStatsView, type SystemView } from "@/shared/api";
import { renderWithClient, stubApi } from "@/test/render";
import { cpuLine, memoryLine } from "./format";
import { SystemPanel } from "./SystemPanel";

const machine: SystemView = {
  python: "3.12.7",
  platform: "Linux-6.6-x86_64",
  cpu_count: 16,
  cpu_limit: 8,
  memory_total_mb: 32768,
  memory_limit_mb: 24576,
  gpus: [{ name: "NVIDIA GeForce RTX 4090", memory_total_mb: 24564, driver_version: "560.35" }],
  torch: "2.5.1",
  torch_cuda: "12.4",
  tools: { "g++": "g++ 13.2.0", nvcc: null, cmake: "cmake version 3.28" },
};

const load: GpuStatsView = {
  gpus: [
    {
      index: 0,
      name: "NVIDIA GeForce RTX 4090",
      utilization_percent: 37,
      memory_used_mb: 6144,
      memory_total_mb: 24564,
      temperature_c: 54,
      power_w: 45.2,
      power_limit_w: 450,
    },
  ],
};

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("SystemPanel", () => {
  it("lists the GPU first, then the machine and its tools", async () => {
    stubApi({ "GET /api/system": machine, "GET /api/system/gpu": load });
    renderWithClient(<SystemPanel />);
    expect(await screen.findByText("NVIDIA GeForce RTX 4090 · 24 GiB · driver 560.35")).toBeInTheDocument();
    expect(screen.getByText("2.5.1 · CUDA 12.4")).toBeInTheDocument();
    expect(screen.getByText("chưa có")).toBeInTheDocument(); // nvcc
  });

  it("shows the container's caps before what the machine has", async () => {
    stubApi({ "GET /api/system": machine, "GET /api/system/gpu": load });
    renderWithClient(<SystemPanel />);
    expect(await screen.findByText("8 luồng (máy có 16)")).toBeInTheDocument();
    expect(screen.getByText("24 GiB (máy có 32 GiB)")).toBeInTheDocument();
  });

  it("shows live GPU load", async () => {
    stubApi({ "GET /api/system": machine, "GET /api/system/gpu": load });
    renderWithClient(<SystemPanel />);
    const stats = await screen.findByRole("region", { name: "Số liệu GPU" });
    expect(within(stats).getByText("37 %")).toBeInTheDocument();
    expect(within(stats).getByText("6,0 GiB / 24,0 GiB")).toBeInTheDocument();
    expect(within(stats).getByText("54 °C")).toBeInTheDocument();
    expect(within(stats).getByText("45 / 450 W")).toBeInTheDocument();
    expect(within(stats).getByRole("progressbar", { name: "Tải GPU" })).toHaveAttribute("aria-valuenow", "37");
    expect(within(stats).getByRole("progressbar", { name: "VRAM GPU" })).toHaveAttribute("aria-valuenow", "25");
  });

  it("does not poll GPU load without a GPU, and explains why", async () => {
    const calls = stubApi({ "GET /api/system": { ...machine, gpus: [], torch_cuda: null } });
    renderWithClient(<SystemPanel />);
    expect(await screen.findByText(/Không thấy GPU/)).toBeInTheDocument();
    expect(screen.getByText("2.5.1 · chỉ CPU")).toBeInTheDocument();
    expect(calls.some((c) => c.key === "GET /api/system/gpu")).toBe(false);
  });

  it("keeps the GPU list when its load cannot be read", async () => {
    stubApi({ "GET /api/system": machine, "GET /api/system/gpu": () => ({ status: 500, body: { detail: "boom" } }) });
    renderWithClient(<SystemPanel />);
    expect(await screen.findByText("Không đọc được số liệu GPU lúc này.")).toBeInTheDocument();
    expect(screen.getByText(/RTX 4090 · 24 GiB/)).toBeInTheDocument();
  });

  it("names each GPU when there are several", async () => {
    const second = { ...load.gpus[0], index: 1, name: "Tesla T4" };
    stubApi({
      "GET /api/system": { ...machine, gpus: [...machine.gpus, { ...machine.gpus[0], name: "Tesla T4" }] },
      "GET /api/system/gpu": { gpus: [...load.gpus, second] },
    });
    renderWithClient(<SystemPanel />);
    const t4 = await screen.findByRole("region", { name: "GPU 1 · Tesla T4" });
    expect(within(t4).getByRole("progressbar", { name: "Tải, GPU 1" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "GPU 0 · NVIDIA GeForce RTX 4090" })).toBeInTheDocument();
  });

  it("polls GPU load while mounted", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      const calls = stubApi({ "GET /api/system": machine, "GET /api/system/gpu": load });
      renderWithClient(<SystemPanel />);
      await screen.findByText("37 %");
      const polls = () => calls.filter((c) => c.key === "GET /api/system/gpu").length;
      const before = polls();
      await act(async () => {
        await vi.advanceTimersByTimeAsync(GPU_STATS_INTERVAL_MS);
      });
      expect(polls()).toBe(before + 1);
    } finally {
      vi.useRealTimers();
    }
  });

  it("reports a failed nvidia-smi, which reads as no GPUs", async () => {
    stubApi({ "GET /api/system": machine, "GET /api/system/gpu": { gpus: [] } });
    renderWithClient(<SystemPanel />);
    expect(await screen.findByText("Không đọc được số liệu GPU lúc này.")).toBeInTheDocument();
  });

  it("refreshes on request", async () => {
    const calls = stubApi({ "GET /api/system": machine, "GET /api/system/gpu": load });
    renderWithClient(<SystemPanel />);
    await screen.findByText(/RTX 4090/);
    await userEvent.click(screen.getByRole("button", { name: "Làm mới" }));
    await waitFor(() => {
      expect(calls.filter((c) => c.key === "GET /api/system")).toHaveLength(2);
    });
  });
});

describe("cpuLine and memoryLine", () => {
  it("show only the machine when there is no tighter cap", () => {
    const uncapped = { ...machine, cpu_limit: null, memory_limit_mb: 32768 };
    expect(cpuLine(uncapped)).toBe("16 luồng");
    expect(memoryLine(uncapped)).toBe("32 GiB");
  });

  it("show a fractional CPU cap and a missing machine size", () => {
    expect(cpuLine({ ...machine, cpu_limit: 2.5, cpu_count: null })).toBe("2,5 luồng");
    expect(memoryLine({ ...machine, memory_limit_mb: null, memory_total_mb: null })).toBe("chưa có");
  });

  it("treat a cap that reads the same as the machine as no cap", () => {
    expect(memoryLine({ ...machine, memory_limit_mb: 32760 })).toBe("32 GiB");
    expect(cpuLine({ ...machine, cpu_limit: 15.99 })).toBe("16 luồng");
  });
});
