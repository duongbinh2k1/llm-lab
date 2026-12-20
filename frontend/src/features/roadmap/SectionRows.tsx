import { useId, useState } from "react";
import { Link } from "react-router";
import type { SectionView } from "@/shared/api";
import { STATUS_LABEL } from "@/shared/lib/labels";
import { paths } from "@/shared/lib/routes";
import { DisclosureButton, ProgressBar, StatusIcon, Tag } from "@/shared/ui";
import { splitSectionTitle } from "./filters";
import styles from "./Roadmap.module.css";

const COLUMNS = 5;

function OutlineDetail({ section }: { section: SectionView }) {
  return (
    <div className={styles.outlineGrid}>
      {section.topics.length > 0 && (
        <div>
          <h4>Chủ đề</h4>
          <ul>
            {section.topics.map((t) => (
              <li key={t}>{t}</li>
            ))}
          </ul>
        </div>
      )}
      {section.project && (
        <div>
          <h4>Dự án</h4>
          <p>{section.project}</p>
        </div>
      )}
      {section.milestones.length > 0 && (
        <div>
          <h4>Cột mốc</h4>
          <ul>
            {section.milestones.map((m) => (
              <li key={m}>{m}</li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

/** One section: a row, plus a detail row with its syllabus when opened. */
export function SectionRows({ section }: { section: SectionView }) {
  const [open, setOpen] = useState(false);
  const detailId = useId();
  const { number, name } = splitSectionTitle(section.title);
  const isOutline = section.status === "outline";
  const target = section.module === null ? null : paths.module(section.module);
  return (
    <>
      <tr className={isOutline ? styles.outline : undefined}>
        <td className={styles.num}>{number}</td>
        <th scope="row">
          <span className={styles.name}>
            {target ? (
              <Link to={target} className={styles.title}>
                {name}
              </Link>
            ) : (
              <span className={styles.title}>{name}</span>
            )}
            <span className={styles.summary}>{section.summary}</span>
          </span>
        </th>
        <td className={styles.tagCell}>
          <Tag tag={section.tag} />
        </td>
        <td className={styles.statusCell}>
          {isOutline ? (
            <DisclosureButton
              expanded={open}
              controls={detailId}
              onToggle={() => {
                setOpen((v) => !v);
              }}
            >
              <StatusIcon status="outline" />
              {STATUS_LABEL.outline}
            </DisclosureButton>
          ) : (
            <span className={styles.status}>
              <StatusIcon status={section.status} />
              {STATUS_LABEL[section.status]}
            </span>
          )}
        </td>
        <td className={styles.progressCell}>
          {!isOutline && (
            <span className={styles.progress}>
              <ProgressBar percent={section.progress.percent} label={`Tiến độ ${name}`} width={72} />
              {section.progress.percent}%
            </span>
          )}
        </td>
      </tr>
      {isOutline && (
        <tr id={detailId} className={styles.detail} hidden={!open}>
          <td />
          <td colSpan={COLUMNS - 1}>
            <OutlineDetail section={section} />
          </td>
        </tr>
      )}
    </>
  );
}
