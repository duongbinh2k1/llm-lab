import { useSearchParams } from "react-router";
import { useRoadmap, type PhaseView } from "@/shared/api";
import { STATUS_LABEL, TAG_LABEL } from "@/shared/lib/labels";
import { ErrorBlock, LoadingBlock, Page, Panel, ProgressBar } from "@/shared/ui";
import {
  countSections,
  filterPhases,
  readFilter,
  STATUS_FILTERS,
  TAG_FILTERS,
  writeFilter,
  type RoadmapFilter,
  type StatusFilter,
} from "./filters";
import { SectionRows } from "./SectionRows";
import styles from "./Roadmap.module.css";

function Filters({ filter, onChange }: { filter: RoadmapFilter; onChange: (next: RoadmapFilter) => void }) {
  return (
    <div className={styles.filters}>
      <div role="group" aria-label="Lọc theo loại" className={styles.segmented}>
        {TAG_FILTERS.map((tag) => (
          <button
            key={tag}
            type="button"
            className={styles.segment}
            aria-pressed={filter.tag === tag}
            onClick={() => {
              onChange({ ...filter, tag });
            }}
          >
            {tag === "all" ? "Tất cả" : TAG_LABEL[tag]}
          </button>
        ))}
      </div>
      <label className={styles.select}>
        Trạng thái
        <select
          value={filter.status}
          onChange={(e) => {
            const status = STATUS_FILTERS.find((s) => s === e.target.value) ?? "all";
            onChange({ ...filter, status });
          }}
        >
          {STATUS_FILTERS.map((s: StatusFilter) => (
            <option key={s} value={s}>
              {s === "all" ? "Mọi trạng thái" : STATUS_LABEL[s]}
            </option>
          ))}
        </select>
      </label>
    </div>
  );
}

function PhaseAside({ phase }: { phase: PhaseView }) {
  if (!phase.sections.some((s) => s.module !== null)) return <>Đề cương</>;
  return (
    <span className={styles.progress}>
      <ProgressBar percent={phase.progress.percent} label={`Tiến độ ${phase.title}`} width={72} />
      {phase.progress.done} / {phase.progress.total} mục
    </span>
  );
}

export function RoadmapPage() {
  const roadmap = useRoadmap();
  const [params, setParams] = useSearchParams();
  const filter = readFilter(params);
  const onChange = (next: RoadmapFilter) => {
    setParams((current) => writeFilter(next, current), { replace: true });
  };

  if (roadmap.isPending) {
    return (
      <Page title="Lộ trình" narrow>
        <LoadingBlock label="Đang tải lộ trình" height={480} />
      </Page>
    );
  }
  if (roadmap.isError) {
    return (
      <Page title="Lộ trình" narrow>
        <ErrorBlock
          error={roadmap.error}
          onRetry={() => {
            void roadmap.refetch();
          }}
        />
      </Page>
    );
  }

  const { total, withLessons } = countSections(roadmap.data);
  const phases = filterPhases(roadmap.data, filter);
  return (
    <Page
      title="Lộ trình"
      lead={`${total} mục, chia thành ${roadmap.data.phases.length} phần. ${withLessons} mục đã có bài để học; mục mờ mới có đề cương, bấm vào để xem.`}
      actions={<Filters filter={filter} onChange={onChange} />}
      narrow
    >
      {phases.length === 0 ? (
        <p className={styles.empty}>Không có mục nào khớp bộ lọc.</p>
      ) : (
        <div className={styles.phases}>
          {phases.map((phase) => (
            <Panel key={phase.id} title={phase.title} aside={<PhaseAside phase={phase} />} subtleHead flush>
              <table className={styles.table}>
                <thead className="visually-hidden">
                  <tr>
                    <th scope="col">Số</th>
                    <th scope="col">Mục</th>
                    <th scope="col">Loại</th>
                    <th scope="col">Trạng thái</th>
                    <th scope="col">Tiến độ</th>
                  </tr>
                </thead>
                <tbody>
                  {phase.sections.map((section) => (
                    <SectionRows key={section.id} section={section} />
                  ))}
                </tbody>
              </table>
            </Panel>
          ))}
        </div>
      )}
    </Page>
  );
}
