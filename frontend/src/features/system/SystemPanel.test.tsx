import { screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { SystemView } from "@/shared/api";
import { renderWithClient, stubApi } from "@/test/render";
import { SystemPanel } from "./SystemPanel";

const machine: SystemView = {
  python: "3.12.7",
  platform: "Linux-6.6-x86_64",
  cpu_count: 16,
  memory_total_mb: 32768,
  gpus: [{ name: "NVIDIA GeForce RTX 4090", memory_total_mb: 24564, driver_version: "560.35" }],
  torch: "2.5.1",
  torch_cuda: "12.4",
  tools: { "g++": "g++ 13.2.0", nvcc: null, cmake: "cmake version 3.28" },
};

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("SystemPanel", () => {
  it("lists the GPU first, then the machine and its tools", async () => {
    stubApi({ "GET /api/system": machine });
    renderWithClient(<SystemPanel />);
    expect(await screen.findByText("NVIDIA GeForce RTX 4090 · 24 GB · driver 560.35")).toBeInTheDocument();
    expect(screen.getByText("2.5.1 · CUDA 12.4")).toBeInTheDocument();
    expect(screen.getByText("32 GB")).toBeInTheDocument();
    expect(screen.getByText("16 luồng")).toBeInTheDocument();
    expect(screen.getByText("chưa có")).toBeInTheDocument(); // nvcc
  });

  it("explains a missing GPU and CPU-only PyTorch", async () => {
    stubApi({ "GET /api/system": { ...machine, gpus: [], torch_cuda: null } });
    renderWithClient(<SystemPanel />);
    expect(await screen.findByText(/Không thấy GPU/)).toBeInTheDocument();
    expect(screen.getByText("2.5.1 · chỉ CPU")).toBeInTheDocument();
  });

  it("refreshes on request", async () => {
    const calls = stubApi({ "GET /api/system": machine });
    renderWithClient(<SystemPanel />);
    await screen.findByText(/RTX 4090/);
    await userEvent.click(screen.getByRole("button", { name: "Làm mới" }));
    expect(calls.filter((c) => c.key === "GET /api/system")).toHaveLength(2);
  });
});
