import type { GpuInfo, GpuStats, SystemView } from "@/shared/api";

export const MISSING = "chưa có";

const decimal = (value: number, digits = 1, fixed = false) =>
  value.toLocaleString("vi-VN", { maximumFractionDigits: digits, minimumFractionDigits: fixed ? digits : 0 });

/**
 * Sizes from the backend are MiB; shown in GiB, the binary unit `nvidia-smi` and the kernel actually use.
 * `fixed` keeps one decimal always, so a live value does not jump between "6 GiB" and "6,1 GiB".
 */
export function gibibytes(mb: number, fixed = false): string {
  return `${decimal(mb / 1024, 1, fixed)} GiB`;
}

export function gpuLine(gpu: GpuInfo): string {
  const parts = [gpu.name];
  if (gpu.memory_total_mb !== null) parts.push(gibibytes(gpu.memory_total_mb));
  if (gpu.driver_version) parts.push(`driver ${gpu.driver_version}`);
  return parts.join(" · ");
}

export function torchLine(system: SystemView): string {
  if (!system.torch) return MISSING;
  return system.torch_cuda ? `${system.torch} · CUDA ${system.torch_cuda}` : `${system.torch} · chỉ CPU`;
}

/**
 * What the lab may use first, then what the machine has: inside a container the VM's numbers are not the
 * container's caps (`--cpus`, `--memory` in container/lab.sh). A cap no tighter than the machine is no cap.
 */
export function cpuLine(system: SystemView): string {
  const { cpu_count: count, cpu_limit: limit } = system;
  if (limit !== null && (count === null || decimal(limit) !== String(count))) {
    return count === null ? `${decimal(limit)} luồng` : `${decimal(limit)} luồng (máy có ${String(count)})`;
  }
  return count === null ? MISSING : `${String(count)} luồng`;
}

export function memoryLine(system: SystemView): string {
  const { memory_total_mb: total, memory_limit_mb: limit } = system;
  // Compared as shown: a cap a few MiB under the machine would read "32 GiB (máy có 32 GiB)".
  if (limit !== null && (total === null || gibibytes(limit) !== gibibytes(total))) {
    return total === null ? gibibytes(limit) : `${gibibytes(limit)} (máy có ${gibibytes(total)})`;
  }
  return total === null ? MISSING : gibibytes(total);
}

/** Rows of the machine panel other than GPUs and tools, in reading order. */
export function machineRows(system: SystemView): readonly [label: string, value: string][] {
  return [
    ["PyTorch", torchLine(system)],
    ["Python", system.python],
    ["CPU", cpuLine(system)],
    ["RAM", memoryLine(system)],
    ["Hệ thống", system.platform],
  ];
}

/** Percent of a part, or null when either side is unknown or the whole is zero. */
export function share(part: number | null, whole: number | null): number | null {
  return part === null || whole === null || whole <= 0 ? null : (part / whole) * 100;
}

/** One GPU's live readings as label/value rows with an optional bar; unknown readings are left out. */
export function gpuLoadRows(gpu: GpuStats): readonly { label: string; value: string; percent: number | null }[] {
  const rows: { label: string; value: string; percent: number | null }[] = [];
  if (gpu.utilization_percent !== null) {
    rows.push({ label: "Tải", value: `${String(gpu.utilization_percent)} %`, percent: gpu.utilization_percent });
  }
  if (gpu.memory_used_mb !== null) {
    const total = gpu.memory_total_mb === null ? "" : ` / ${gibibytes(gpu.memory_total_mb, true)}`;
    rows.push({
      label: "VRAM",
      value: `${gibibytes(gpu.memory_used_mb, true)}${total}`,
      percent: share(gpu.memory_used_mb, gpu.memory_total_mb),
    });
  }
  if (gpu.temperature_c !== null) {
    rows.push({ label: "Nhiệt độ", value: `${String(gpu.temperature_c)} °C`, percent: null });
  }
  if (gpu.power_w !== null) {
    const power = decimal(gpu.power_w, 0);
    rows.push({
      label: "Công suất",
      value: gpu.power_limit_w === null ? `${power} W` : `${power} / ${decimal(gpu.power_limit_w, 0)} W`,
      percent: share(gpu.power_w, gpu.power_limit_w),
    });
  }
  return rows;
}
