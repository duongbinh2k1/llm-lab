import { useId } from "react";
import type { GpuStats } from "@/shared/api";
import { GPU_STATS_INTERVAL_MS, useGpuStats } from "@/shared/api";
import { ProgressBar } from "@/shared/ui";
import { gpuLoadRows } from "./format";
import styles from "./System.module.css";

type Props = { gpuCount: number };

/** Live load of each GPU, polled while the page is visible; names come from the static list above it. */
export function GpuLoad({ gpuCount }: Props) {
  const stats = useGpuStats(gpuCount > 0);
  if (gpuCount === 0) return null;
  // A data-less query goes back to pending on each refetch, so "has failed at least once" keeps the message steady.
  // An empty list means nvidia-smi failed: the static list above says there is a GPU.
  const failed = stats.isError || (!stats.data && stats.errorUpdateCount > 0) || stats.data?.gpus.length === 0;
  if (failed) return <p className={styles.none}>Không đọc được số liệu GPU lúc này.</p>;
  if (!stats.data) return null;

  const several = stats.data.gpus.length > 1;
  return (
    <div className={styles.load}>
      {stats.data.gpus.map((gpu) => (
        <GpuReadings key={gpu.index} gpu={gpu} showName={several} />
      ))}
      <p className={styles.hint}>Cập nhật mỗi {String(GPU_STATS_INTERVAL_MS / 1000)} giây</p>
    </div>
  );
}

function GpuReadings({ gpu, showName }: { gpu: GpuStats; showName: boolean }) {
  const headingId = useId();
  const title = `GPU ${String(gpu.index)} · ${gpu.name}`;
  return (
    <section aria-labelledby={showName ? headingId : undefined} aria-label={showName ? undefined : "Số liệu GPU"}>
      {showName && (
        <h4 id={headingId} className={styles.gpuTitle}>
          {title}
        </h4>
      )}
      <dl className={styles.rows}>
        {gpuLoadRows(gpu).map((row) => (
          <div key={row.label} className={styles.meterRow}>
            <dt>{row.label}</dt>
            <dd className={styles.meterValue}>{row.value}</dd>
            {row.percent !== null && (
              <dd className={styles.meterBar}>
                <ProgressBar
                  percent={row.percent}
                  label={showName ? `${row.label}, GPU ${String(gpu.index)}` : `${row.label} GPU`}
                  width={120}
                />
              </dd>
            )}
          </div>
        ))}
      </dl>
    </section>
  );
}
