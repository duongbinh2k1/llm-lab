import type { GpuInfo, SystemView } from "@/shared/api";

export const MISSING = "chưa có";

export function gigabytes(mb: number): string {
  return `${(mb / 1024).toLocaleString("vi-VN", { maximumFractionDigits: 1 })} GB`;
}

export function gpuLine(gpu: GpuInfo): string {
  const parts = [gpu.name];
  if (gpu.memory_total_mb !== null) parts.push(gigabytes(gpu.memory_total_mb));
  if (gpu.driver_version) parts.push(`driver ${gpu.driver_version}`);
  return parts.join(" · ");
}

export function torchLine(system: SystemView): string {
  if (!system.torch) return MISSING;
  return system.torch_cuda ? `${system.torch} · CUDA ${system.torch_cuda}` : `${system.torch} · chỉ CPU`;
}

/** Rows of the machine panel other than GPUs and tools, in reading order. */
export function machineRows(system: SystemView): readonly [label: string, value: string][] {
  return [
    ["PyTorch", torchLine(system)],
    ["Python", system.python],
    ["CPU", system.cpu_count === null ? MISSING : `${String(system.cpu_count)} luồng`],
    ["RAM", system.memory_total_mb === null ? MISSING : gigabytes(system.memory_total_mb)],
    ["Hệ thống", system.platform],
  ];
}
