import { useId } from "react";
import { useSystem } from "@/shared/api";
import { Button, ErrorBlock, LoadingBlock, Panel } from "@/shared/ui";
import { gpuLine, machineRows, MISSING } from "./format";
import { GpuLoad } from "./GpuLoad";
import styles from "./System.module.css";

/** What the lab runs on: GPU first, since most exercises past the basics need one (docs/07). */
export function SystemPanel() {
  const system = useSystem();
  const gpuId = useId();
  const toolsId = useId();
  const refresh = (
    <Button
      variant="ghost"
      busy={system.isFetching}
      onClick={() => {
        void system.refetch();
      }}
    >
      {system.isFetching ? "Đang đọc…" : "Làm mới"}
    </Button>
  );

  return (
    <Panel title="Máy" aside={refresh}>
      {system.isPending && <LoadingBlock label="Đang đọc thông tin máy" height={220} />}
      {system.isError && (
        <ErrorBlock
          error={system.error}
          onRetry={() => {
            void system.refetch();
          }}
        />
      )}
      {system.data && (
        <div className={styles.body}>
          <section aria-labelledby={gpuId}>
            <h3 id={gpuId} className={styles.heading}>
              GPU
            </h3>
            {system.data.gpus.length > 0 ? (
              <ul role="list" className={styles.gpus}>
                {system.data.gpus.map((gpu, index) => (
                  <li key={`${String(index)}-${gpu.name}`} className={styles.gpu}>
                    {gpuLine(gpu)}
                  </li>
                ))}
              </ul>
            ) : (
              <p className={styles.none}>
                Không thấy GPU: <code>nvidia-smi</code> không có hoặc không chạy được. Trong container, GPU đi qua CDI.
              </p>
            )}
            <GpuLoad gpuCount={system.data.gpus.length} />
          </section>
          <dl className={styles.rows}>
            {machineRows(system.data).map(([label, value]) => (
              <div key={label} className={styles.row}>
                <dt>{label}</dt>
                <dd>{value}</dd>
              </div>
            ))}
          </dl>
          <section aria-labelledby={toolsId}>
            <h3 id={toolsId} className={styles.heading}>
              Công cụ
            </h3>
            <dl className={styles.rows}>
              {Object.entries(system.data.tools).map(([tool, version]) => (
                <div key={tool} className={styles.row}>
                  <dt className={styles.mono}>{tool}</dt>
                  <dd className={version ? undefined : styles.missing}>{version ?? MISSING}</dd>
                </div>
              ))}
            </dl>
          </section>
        </div>
      )}
    </Panel>
  );
}
