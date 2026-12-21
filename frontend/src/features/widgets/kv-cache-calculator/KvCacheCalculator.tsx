import { useState, type CSSProperties } from "react";
import { SegmentedControl, Select, TextInput } from "@/shared/ui";
import type { WidgetProps } from "../contract";
import {
  alternatives,
  bytesPerToken,
  cacheBytes,
  cachedTokens,
  DTYPE_IDS,
  DTYPES,
  elementsPerTokenPerLayer,
  findPreset,
  formatBytes,
  formatCount,
  isDtypeId,
  PRESETS,
  requirePreset,
  type AttentionConfig,
  type DtypeId,
} from "../kvcache";
import {
  FIELD_HINTS,
  FIELD_LABELS,
  FIELD_SUFFIX,
  fieldsFor,
  fieldsFrom,
  LIMITS,
  MAX_BUDGET_GIB,
  parseFields,
  type FieldId,
  type Fields,
  type Parsed,
} from "./fields";
import styles from "./KvCacheCalculator.module.css";

const CUSTOM = "custom";
const GIB = 2 ** 30;
const DEFAULT_PRESET = requirePreset("llama-3-8b");

type Settings = { presetId: string; kind: AttentionConfig["kind"]; fields: Fields; dtype: DtypeId };

function intIn(v: unknown, [lo, hi]: readonly [number, number], fallback: number): number {
  return typeof v === "number" && Number.isInteger(v) && v >= lo && v <= hi ? v : fallback;
}

/** Props are content, written by hand: anything unusable falls back to a default instead of breaking the lesson. */
function initialSettings(props: WidgetProps["props"]): Settings {
  const preset = findPreset(props.preset) ?? DEFAULT_PRESET;
  const budget = typeof props.budget === "number" && props.budget > 0 && props.budget <= MAX_BUDGET_GIB ? props.budget : 60;
  return {
    presetId: preset.id,
    kind: preset.config.kind,
    fields: fieldsFrom(preset, intIn(props.context, LIMITS.seqLen, 8192), intIn(props.batch, LIMITS.batch, 1), budget),
    dtype: isDtypeId(props.dtype) ? props.dtype : "bf16",
  };
}

/** `:::widget kv-cache-calculator {"preset": "llama-3-8b", "context": 8192, "batch": 1, "dtype": "bf16", "budget": 60}`. */
export function KvCacheCalculator({ props }: WidgetProps) {
  const [settings, setSettings] = useState(() => initialSettings(props));
  const { presetId, kind, fields, dtype } = settings;
  const parsed = parseFields(kind, fields);

  const choosePreset = (id: string) => {
    const preset = findPreset(id);
    if (!preset) {
      setSettings((s) => ({ ...s, presetId: CUSTOM }));
      return;
    }
    setSettings((s) => ({
      ...s,
      presetId: preset.id,
      kind: preset.config.kind,
      // The workload (context, batch, budget) stays: only the model changes.
      fields: { ...fieldsFrom(preset, 1, 1, 1), seqLen: s.fields.seqLen, batch: s.fields.batch, budget: s.fields.budget },
    }));
  };

  const edit = (id: FieldId, value: string) => {
    const modelField = id !== "seqLen" && id !== "batch" && id !== "budget";
    setSettings((s) => ({ ...s, presetId: modelField ? CUSTOM : s.presetId, fields: { ...s.fields, [id]: value } }));
  };

  const field = (id: FieldId) => (
    <TextInput
      key={id}
      label={FIELD_LABELS[id]}
      value={fields[id]}
      inputMode={id === "budget" ? "decimal" : "numeric"}
      mono
      {...(FIELD_HINTS[id] ? { hint: FIELD_HINTS[id] } : {})}
      suffix={FIELD_SUFFIX[id] ?? null}
      error={parsed.ok ? null : (parsed.errors[id] ?? null)}
      onChange={(e) => {
        edit(id, e.target.value);
      }}
    />
  );

  return (
    <div className={styles.root}>
      <div className={styles.top}>
        <div className={styles.model}>
          <Select
            label="Model"
            value={presetId}
            block
            options={[
              ...PRESETS.map((p) => ({ value: p.id, label: p.label })),
              { value: CUSTOM, label: "Tự nhập (sửa các ô bên dưới)" },
            ]}
            onChange={choosePreset}
          />
        </div>
        <SegmentedControl
          label="Kiểu phần tử"
          value={dtype}
          options={DTYPE_IDS.map((id) => ({ value: id, label: DTYPES[id].label }))}
          onChange={(d) => {
            setSettings((s) => ({ ...s, dtype: d }));
          }}
        />
      </div>

      <fieldset className={styles.group}>
        <legend>Kiến trúc attention{kind === "mla" ? " (MLA)" : ""}</legend>
        <div className={styles.fields}>{fieldsFor(kind).map(field)}</div>
      </fieldset>
      <fieldset className={styles.group}>
        <legend>Tải</legend>
        <div className={styles.fields}>{(["seqLen", "batch", "budget"] as const).map(field)}</div>
      </fieldset>

      {parsed.ok ? <Results parsed={parsed.value} dtype={dtype} /> : <p className={styles.invalid} role="status">Sửa các ô đang báo lỗi để xem kết quả.</p>}
    </div>
  );
}

function Results({ parsed, dtype }: { parsed: Parsed; dtype: DtypeId }) {
  const { config, window, seqLen, batch, budgetGiB } = parsed;
  const element = DTYPES[dtype].bytes;
  const perLayer = elementsPerTokenPerLayer(config);
  const perToken = bytesPerToken(config, dtype);
  const kept = cachedTokens(seqLen, window);
  const perSequence = cacheBytes(config, dtype, seqLen, 1, window);
  const total = perSequence * batch;
  const budget = budgetGiB * GIB;
  const fitSequences = Math.floor(budget / perSequence);
  const fitTokens = Math.floor(budget / perToken);
  const formula =
    config.kind === "mla"
      ? `(${String(config.latentDim)} + ${String(config.ropeDim)}) × ${String(config.layers)} layer × ${String(element)} byte`
      : `2 × ${String(config.layers)} layer × ${String(config.kvHeads)} KV head × ${String(config.headDim)} × ${String(element)} byte`;

  return (
    <div className={styles.results}>
      <dl className={styles.readout}>
        <dt>Mỗi token</dt>
        <dd>
          <strong>{formatBytes(perToken)}</strong> <span className={styles.detail}>{`= ${formula} = ${formatCount(perToken)} byte`}</span>
        </dd>
        <dt>Một sequence</dt>
        <dd>
          <strong>{formatBytes(perSequence)}</strong>{" "}
          <span className={styles.detail}>
            {formatCount(kept)} token trong cache{kept < seqLen ? ` (sliding window giữ ${formatCount(kept)} trên ${formatCount(seqLen)})` : ""}
          </span>
        </dd>
        <dt>Cả batch</dt>
        <dd>
          <strong>{formatBytes(total)}</strong> <span className={styles.detail}>{formatCount(batch)} sequence</span>
        </dd>
        <dt>Vừa {String(budgetGiB).replace(".", ",")} GiB</dt>
        <dd>
          <strong>{formatCount(fitSequences)} sequence</strong>{" "}
          <span className={styles.detail}>
            dài {formatCount(seqLen)} token, tức {formatCount(fitTokens)} token cache tổng cộng
          </span>
        </dd>
      </dl>
      <Comparison config={config} dtype={dtype} current={perLayer} />
    </div>
  );
}

function Comparison({ config, dtype, current }: { config: AttentionConfig; dtype: DtypeId; current: number }) {
  const rows = alternatives(config);
  const largest = Math.max(...rows.map((r) => r.elements));
  const bytes = (elements: number) => elements * config.layers * DTYPES[dtype].bytes;
  return (
    <figure className={styles.compare}>
      <figcaption>Cùng model, nếu đổi cách tổ chức K/V (mỗi token, mọi layer)</figcaption>
      <ul>
        {rows.map((r) => (
          <li key={r.label} className={r.current ? styles.current : undefined}>
            <span className={styles.rowLabel}>
              {r.label}
              {r.current ? " (model này)" : ""}
            </span>
            <span className={styles.track} aria-hidden="true">
              <span className={styles.fill} style={{ "--share": `${String((r.elements / largest) * 100)}%` } as CSSProperties} />
            </span>
            <span className={styles.rowValue}>
              {`${formatBytes(bytes(r.elements))}${r.elements !== current ? ` · ×${formatRatio(r.elements / current)}` : ""}`}
            </span>
          </li>
        ))}
      </ul>
    </figure>
  );
}

const RATIO = new Intl.NumberFormat("vi-VN", { maximumFractionDigits: 2 });

function formatRatio(r: number): string {
  return RATIO.format(r);
}
