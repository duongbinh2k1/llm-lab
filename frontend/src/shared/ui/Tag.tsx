import type { Tag as TagValue } from "@/shared/api";
import { TAG_LABEL } from "@/shared/lib/labels";
import { cx } from "@/shared/lib/cx";
import styles from "./Tag.module.css";

export function Tag({ tag }: { tag: TagValue }) {
  return <span className={cx(styles.tag, styles[tag])}>{TAG_LABEL[tag]}</span>;
}
