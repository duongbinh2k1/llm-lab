import { useState } from "react";
import { cx } from "@/shared/lib/cx";
import { SegmentedControl, Slider } from "@/shared/ui";
import type { WidgetProps } from "../contract";
import { FORMATS, round, type FloatFormat, type FormatId } from "../float";
import { formatShort } from "../format";
import { failure, naiveSoftmax, shiftIsExact, stableSoftmax, type Failure, type SoftmaxRun } from "./softmax";
import styles from "./SoftmaxPlayground.module.css";

const LOGIT_RANGE = 10;
const SHIFT_RANGE = 1000;
// Coarse enough to sweep ±1000 from the keyboard; the per-logit sliders give the fine control.
const SHIFT_STEP = 5;
const MAX_LOGITS = 6;
const DEFAULT_LOGITS = [1, 2, 3];

/** Softmax runs in FP32, FP16 or BF16 in practice; the FP8 formats are storage formats, not for softmax. */
const SOFTMAX_FORMAT_IDS = ["fp32", "fp16", "bf16"] as const satisfies readonly FormatId[];
type SoftmaxFormatId = (typeof SOFTMAX_FORMAT_IDS)[number];

function isSoftmaxFormat(value: unknown): value is SoftmaxFormatId {
  return SOFTMAX_FORMAT_IDS.some((id) => id === value);
}

type Settings = { format: SoftmaxFormatId; logits: number[]; shift: number };

function clamp(v: number, limit: number): number {
  return Math.min(Math.max(v, -limit), limit);
}

/** Props are content, written by hand: anything unusable falls back to a default instead of breaking the lesson. */
function initialSettings(props: WidgetProps["props"]): Settings {
  const raw = props.logits;
  const logits =
    Array.isArray(raw) && raw.length >= 2 && raw.length <= MAX_LOGITS && raw.every((v) => typeof v === "number" && Number.isFinite(v))
      ? raw.map((v: number) => clamp(v, LOGIT_RANGE))
      : DEFAULT_LOGITS;
  const shift =
    typeof props.shift === "number" && Number.isFinite(props.shift) ? clamp(Math.round(props.shift / SHIFT_STEP) * SHIFT_STEP, SHIFT_RANGE) : 0;
  return { format: isSoftmaxFormat(props.format) ? props.format : "fp32", logits, shift };
}

const FAILURE_TEXT: Readonly<Record<Exclude<Failure, null>, string>> = {
  overflow: "exp tràn thành inf, và inf / inf = NaN.",
  "sum-overflow": "từng exp còn hữu hạn nhưng tổng của chúng tràn thành inf, nên mọi xác suất thành 0.",
  underflow: "mọi exp làm tròn về 0, và 0 / 0 = NaN.",
};

/** `:::widget softmax-playground {"logits": [1, 2, 3], "shift": 0, "format": "fp32"}`: all props optional. */
export function SoftmaxPlayground({ props }: WidgetProps) {
  const [settings, setSettings] = useState(() => initialSettings(props));
  const format = FORMATS[settings.format];
  const logits = settings.logits.map((x) => x + settings.shift);
  const naive = naiveSoftmax(format, logits);
  const stable = stableSoftmax(format, logits);
  const naiveFailure = failure(naive);
  const stableNote = shiftIsExact(format, settings.logits, settings.shift)
    ? "Bản trừ max không đổi khi c thay đổi."
    : `Bản trừ max lệch đi chỉ vì chính các logit x + c đã bị làm tròn khi lưu bằng ${format.label}.`;

  return (
    <div className={styles.root}>
      <div className={styles.controls}>
        <SegmentedControl
          label="Định dạng"
          value={settings.format}
          options={SOFTMAX_FORMAT_IDS.map((id) => ({ value: id, label: FORMATS[id].label }))}
          onChange={(id) => {
            setSettings((s) => ({ ...s, format: id }));
          }}
        />
        <div className={styles.shift}>
          <Slider
            label="Cộng c vào mọi logit"
            value={settings.shift}
            min={-SHIFT_RANGE}
            max={SHIFT_RANGE}
            step={SHIFT_STEP}
            format={(v) => `c = ${formatShort(v)}`}
            onChange={(shift) => {
              setSettings((s) => ({ ...s, shift }));
            }}
          />
        </div>
      </div>

      <div className={styles.logits}>
        {settings.logits.map((x, i) => (
          <Slider
            key={i}
            label={`x${String(i + 1)}`}
            value={x}
            min={-LOGIT_RANGE}
            max={LOGIT_RANGE}
            step={0.5}
            format={formatShort}
            onChange={(v) => {
              setSettings((s) => ({ ...s, logits: s.logits.map((old, j) => (j === i ? v : old)) }));
            }}
          />
        ))}
      </div>

      <p className={cx(styles.verdict, naiveFailure && styles.broken)}>
        {naiveFailure ? `Bản ngây thơ hỏng: ${FAILURE_TEXT[naiveFailure]}` : "Bản ngây thơ vẫn đúng ở các logit này."} {stableNote}
      </p>
      {/* Announced only when the verdict flips, not on every slider step. */}
      <p className="visually-hidden" role="status">
        {naiveFailure ? "Bản ngây thơ hỏng." : "Bản ngây thơ đúng."}
      </p>

      <Table format={format} logits={logits} naive={naive} stable={stable} />
    </div>
  );
}

function Cell({ value }: { value: number }) {
  return <td className={cx(styles.num, !Number.isFinite(value) && styles.bad)}>{formatShort(value)}</td>;
}

function Bar({ p }: { p: number }) {
  if (Number.isNaN(p)) return <span className={cx(styles.bar, styles.nanBar)} aria-hidden="true" />;
  return (
    <span className={styles.bar} aria-hidden="true">
      <span className={styles.fill} style={{ width: `${String(Math.min(Math.max(p, 0), 1) * 100)}%` }} />
    </span>
  );
}

function Probability({ p }: { p: number }) {
  return (
    <td>
      <span className={styles.probability}>
        <Bar p={p} />
        <span className={cx(styles.num, Number.isNaN(p) && styles.bad)}>{formatShort(p)}</span>
      </span>
    </td>
  );
}

type TableProps = { format: FloatFormat; logits: number[]; naive: SoftmaxRun; stable: SoftmaxRun };

function Table({ format, logits, naive, stable }: TableProps) {
  return (
    // Focusable so keyboard users can scroll it on a narrow screen.
    <div className={styles.scroll} role="region" aria-label="Bảng so sánh softmax" tabIndex={0}>
      <table className={styles.table}>
        <caption className="visually-hidden">Softmax ngây thơ và softmax trừ max, mọi bước làm tròn theo {format.label}</caption>
        <thead>
          <tr>
            <th scope="col">logit x + c</th>
            <th scope="col">exp(x)</th>
            <th scope="col">ngây thơ</th>
            <th scope="col">exp(x − max)</th>
            <th scope="col">trừ max</th>
          </tr>
        </thead>
        <tbody>
          {logits.map((x, i) => (
            <tr key={i}>
              <Cell value={round(format, x)} />
              <Cell value={naive.exps[i] ?? Number.NaN} />
              <Probability p={naive.probabilities[i] ?? Number.NaN} />
              <Cell value={stable.exps[i] ?? Number.NaN} />
              <Probability p={stable.probabilities[i] ?? Number.NaN} />
            </tr>
          ))}
        </tbody>
        <tfoot>
          <tr>
            <th scope="row">tổng</th>
            <Cell value={naive.sum} />
            <td />
            <Cell value={stable.sum} />
            <td />
          </tr>
        </tfoot>
      </table>
    </div>
  );
}
