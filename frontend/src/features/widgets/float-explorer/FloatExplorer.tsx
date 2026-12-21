import { useState, type CSSProperties } from "react";
import { Button, SegmentedControl, TextInput, ToggleButton } from "@/shared/ui";
import {
  FORMAT_IDS,
  FORMATS,
  bias,
  bitAt,
  classify,
  decode,
  encode,
  exactDecimal,
  fields,
  isFormatId,
  limits,
  parseNumber,
  toggleBit,
  totalBits,
  hasInfinity,
  ulp,
  type FloatClass,
  type FloatFormat,
  type FormatId,
} from "../float";
import { formatShort, withComma } from "../format";
import type { WidgetProps } from "../contract";
import styles from "./FloatExplorer.module.css";

const CLASS_LABEL: Readonly<Record<FloatClass, string>> = {
  zero: "số 0",
  subnormal: "subnormal (không có bit 1 ẩn)",
  normal: "normal",
  infinity: "vô cực",
  nan: "NaN",
};

const FIELD_COLOUR = {
  sign: "var(--bits-sign)",
  exponent: "var(--bits-exponent)",
  fraction: "var(--bits-fraction)",
} as const;

type Field = keyof typeof FIELD_COLOUR;

type State = {
  format: FormatId;
  bits: number;
  /** The number the learner typed, when the bits came from it: the rounding error is measured against it. */
  typed: number | null;
};

function initialState(props: WidgetProps["props"]): State {
  const format = isFormatId(props.format) ? props.format : "fp16";
  const typed = typeof props.value === "number" && Number.isFinite(props.value) ? props.value : 0.1;
  return { format, bits: encode(FORMATS[format], typed), typed };
}

/** `:::widget float-explorer {"format": "fp16", "value": 0.1}`: both props optional. */
export function FloatExplorer({ props }: WidgetProps) {
  const [state, setState] = useState(() => initialState(props));
  const [draft, setDraft] = useState(() => (state.typed === null ? "" : withComma(String(state.typed))));
  const [error, setError] = useState<string | null>(null);
  const format = FORMATS[state.format];

  const apply = () => {
    const value = parseNumber(draft);
    if (value === null) {
      setError("Nhập một số, ví dụ 0,1 hoặc -1e5 (cũng nhận inf và nan).");
      return;
    }
    setError(null);
    setState((s) => ({ ...s, bits: encode(FORMATS[s.format], value), typed: value }));
  };

  return (
    <div className={styles.root}>
      <div className={styles.controls}>
        <SegmentedControl
          label="Định dạng"
          value={state.format}
          options={FORMAT_IDS.map((id) => ({ value: id, label: FORMATS[id].shortLabel }))}
          onChange={(id) => {
            // Keep the number, not the bits: the same value, rounded into the new format.
            setState((s) => {
              const value = s.typed ?? decode(FORMATS[s.format], s.bits);
              return { format: id, bits: encode(FORMATS[id], value), typed: s.typed };
            });
          }}
        />
        <form
          className={styles.entry}
          onSubmit={(e) => {
            e.preventDefault();
            apply();
          }}
        >
          <TextInput
            label="Số thập phân"
            mono
            value={draft}
            error={error}
            onChange={(e) => {
              setDraft(e.target.value);
            }}
          />
          <Button type="submit">Làm tròn vào {format.label}</Button>
        </form>
      </div>

      <BitRow
        format={format}
        bits={state.bits}
        onToggle={(index) => {
          setState((s) => ({ ...s, bits: toggleBit(s.bits, index), typed: null }));
        }}
      />
      <Readout format={format} bits={state.bits} typed={state.typed} />
    </div>
  );
}

function fieldOf(format: FloatFormat, index: number): Field {
  if (index === totalBits(format) - 1) return "sign";
  return index >= format.fractionBits ? "exponent" : "fraction";
}

const FIELD_NAME: Readonly<Record<Field, string>> = { sign: "dấu", exponent: "mũ", fraction: "định trị" };

function BitRow({ format, bits, onToggle }: { format: FloatFormat; bits: number; onToggle: (index: number) => void }) {
  const groups: { field: Field; indices: number[] }[] = [];
  for (let index = totalBits(format) - 1; index >= 0; index--) {
    const field = fieldOf(format, index);
    const last = groups.at(-1);
    if (last?.field === field) last.indices.push(index);
    else groups.push({ field, indices: [index] });
  }
  return (
    <div className={styles.bits} role="group" aria-label={`${String(totalBits(format))} bit của ${format.label}, bấm để đổi từng bit`}>
      {groups.map(({ field, indices }) => (
        <div key={field} className={styles.field} style={{ "--toggle-accent": FIELD_COLOUR[field] } as CSSProperties}>
          <span className={styles.fieldName}>
            {FIELD_NAME[field]} · {indices.length} bit
          </span>
          <span className={styles.fieldBits}>
            {indices.map((index) => (
              <ToggleButton
                key={index}
                pressed={bitAt(bits, index) === 1}
                label={`bit ${String(index)} (${FIELD_NAME[field]})`}
                onChange={() => {
                  onToggle(index);
                }}
              >
                {bitAt(bits, index)}
              </ToggleButton>
            ))}
          </span>
        </div>
      ))}
    </div>
  );
}

function formula(format: FloatFormat, bits: number): string {
  const { sign, exponent, fraction } = fields(format, bits);
  const kind = classify(format, bits);
  const frac = `${String(fraction)}/2^${String(format.fractionBits)}`;
  if (kind === "normal") return `(−1)^${String(sign)} × 2^(${String(exponent)} − ${String(bias(format))}) × (1 + ${frac})`;
  if (kind === "subnormal" || kind === "zero") return `(−1)^${String(sign)} × 2^(1 − ${String(bias(format))}) × (0 + ${frac})`;
  if (kind === "infinity") return "mũ toàn bit 1, định trị 0: vô cực";
  return hasInfinity(format) ? "mũ toàn bit 1, định trị khác 0: NaN" : "mũ và định trị toàn bit 1: NaN (E4M3 không có vô cực)";
}

function Readout({ format, bits, typed }: { format: FloatFormat; bits: number; typed: number | null }) {
  const value = decode(format, bits);
  const gap = ulp(format, bits);
  const { exponent } = fields(format, bits);
  const kind = classify(format, bits);
  const error = typed !== null && Number.isFinite(typed) && Number.isFinite(value) ? value - typed : null;
  const { max, epsilon } = limits(format);
  const overflowed = typed !== null && Number.isFinite(typed) && !Number.isFinite(value);
  return (
    <dl className={styles.readout}>
      <dt>Giá trị lưu được</dt>
      <dd className={styles.value}>
        {Number.isFinite(value) ? withComma(exactDecimal(value)) : formatShort(value)}
      </dd>
      <dt>Loại</dt>
      <dd>
        {CLASS_LABEL[kind]}
        {kind === "normal" || kind === "subnormal" ? ` · mũ thật ${String(Math.max(exponent, 1) - bias(format))}` : ""}
      </dd>
      <dt>Công thức</dt>
      <dd className={styles.mono}>{formula(format, bits)}</dd>
      {error !== null && (
        <>
          <dt>Sai số làm tròn</dt>
          <dd className={styles.mono}>
            {error === 0 ? "0 (biểu diễn chính xác)" : `${formatShort(error)} (tương đối ${formatShort(Math.abs(error / (typed ?? 1)))})`}
          </dd>
        </>
      )}
      {overflowed && (
        <>
          <dt>Tràn số</dt>
          <dd className={styles.mono}>
            vượt {formatShort(max)} → {kind === "nan" ? "NaN (định dạng này không có vô cực)" : "vô cực"}
          </dd>
        </>
      )}
      {gap !== null ? (
        <>
          <dt>Tới số kế tiếp</dt>
          <dd className={styles.mono}>{formatShort(gap)}</dd>
        </>
      ) : (
        kind !== "nan" &&
        kind !== "infinity" && (
          <>
            <dt>Tới số kế tiếp</dt>
            <dd className={styles.mono}>không có: đây là số lớn nhất</dd>
          </>
        )
      )}
      <dt>Giới hạn {format.label}</dt>
      <dd className={styles.mono}>
        lớn nhất {formatShort(max)} · epsilon {formatShort(epsilon)}
      </dd>
    </dl>
  );
}
