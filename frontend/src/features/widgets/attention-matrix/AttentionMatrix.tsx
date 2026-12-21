import { useMemo, useState, type CSSProperties } from "react";
import { cx } from "@/shared/lib/cx";
import { Checkbox, SegmentedControl } from "@/shared/ui";
import type { WidgetProps } from "../contract";
import { formatShort } from "../format";
import { gaussianMatrix, inkFor, meanPeak, scores, scoreSpread, softmaxRows, type Matrix } from "./attention";
import styles from "./AttentionMatrix.module.css";

const DIMS = ["4", "16", "64", "256"] as const;
type Dim = (typeof DIMS)[number];
type View = "scores" | "weights";

const DEFAULT_TOKENS = ["Con", "mèo", "ngồi", "trên", "tấm", "thảm"];
const MAX_TOKENS = 8;
const MAX_TOKEN_CHARS = 12;
// Fixed seeds: Q and K are random but identical on every visit, so the lesson can refer to what is shown.
const SEED_Q = 11;
const SEED_K = 29;

type Settings = { tokens: string[]; dim: Dim; scaled: boolean; causal: boolean; view: View };

function isDim(v: unknown): v is Dim {
  return typeof v === "string" && (DIMS as readonly string[]).includes(v);
}

function isStringArray(value: unknown): value is string[] {
  return Array.isArray(value) && value.every((t) => typeof t === "string");
}

const GRAPHEMES = new Intl.Segmenter("vi", { granularity: "grapheme" });

/** Trimmed and cut by grapheme (what a reader sees as one character), so no diacritic or emoji is ever split. */
function clipToken(token: string): string {
  return Array.from(GRAPHEMES.segment(token.trim()), (g) => g.segment)
    .slice(0, MAX_TOKEN_CHARS)
    .join("");
}

/** Props are content, written by hand: anything unusable falls back to a default instead of breaking the lesson. */
function initialSettings(props: WidgetProps["props"]): Settings {
  const raw = props.tokens;
  const tokens =
    isStringArray(raw) && raw.length >= 2 && raw.length <= MAX_TOKENS && raw.every((t) => t.trim() !== "")
      ? raw.map(clipToken)
      : DEFAULT_TOKENS;
  const dim = typeof props.dk === "number" ? String(props.dk) : null;
  return {
    tokens,
    dim: isDim(dim) ? dim : "64",
    scaled: typeof props.scaled === "boolean" ? props.scaled : true,
    causal: typeof props.causal === "boolean" ? props.causal : false,
    view: props.view === "scores" ? "scores" : "weights",
  };
}

/**
 * `:::widget attention-matrix {"tokens": [...], "dk": 64, "scaled": true, "causal": false, "view": "weights"}`,
 * all props optional. Q and K are random N(0, 1): the widget shows shapes and statistics, not meaning.
 */
export function AttentionMatrix({ props }: WidgetProps) {
  const [settings, setSettings] = useState(() => initialSettings(props));
  const { tokens, dim, scaled, causal, view } = settings;
  const n = tokens.length;
  const dk = Number(dim);

  const { s, w } = useMemo(() => {
    const q = gaussianMatrix(n, dk, SEED_Q);
    const k = gaussianMatrix(n, dk, SEED_K);
    const s = scores(q, k, { scaled, causal });
    return { s, w: softmaxRows(s) };
  }, [n, dk, scaled, causal]);

  const update = (patch: Partial<Settings>) => {
    setSettings((old) => ({ ...old, ...patch }));
  };

  return (
    <div className={styles.root}>
      <div className={styles.controls}>
        <SegmentedControl
          label="d_k"
          value={dim}
          options={DIMS.map((d) => ({ value: d, label: d }))}
          onChange={(d) => {
            update({ dim: d });
          }}
        />
        <SegmentedControl
          label="Hiển thị"
          value={view}
          options={[
            { value: "scores", label: "Điểm" },
            { value: "weights", label: "Trọng số" },
          ]}
          onChange={(v) => {
            update({ view: v });
          }}
        />
        <div className={styles.toggles}>
          <Checkbox
            checked={scaled}
            onChange={(v) => {
              update({ scaled: v });
            }}
          >
            Chia cho √d_k
          </Checkbox>
          <Checkbox
            checked={causal}
            onChange={(v) => {
              update({ causal: v });
            }}
          >
            Mask nhân quả
          </Checkbox>
        </div>
      </div>

      <dl className={styles.stats}>
        <div>
          <dt>Độ lệch chuẩn của điểm</dt>
          <dd>{formatShort(round2(scoreSpread(s)))}</dd>
        </div>
        <div>
          <dt>Trọng số lớn nhất, trung bình các hàng có từ 2 key</dt>
          <dd>{formatShort(round2(meanPeak(w, s)))}</dd>
        </div>
      </dl>

      <Grid tokens={tokens} values={view === "scores" ? s : w} view={view} causal={causal} caption={caption(view, dk, scaled, causal)} />
    </div>
  );
}

/** Two decimals, and never −0: a tiny negative score reads as 0, not "-0". */
function round2(x: number): number {
  return Math.round(x * 100) / 100 + 0;
}

function caption(view: View, dk: number, scaled: boolean, causal: boolean): string {
  const what = view === "scores" ? `Điểm q·k${scaled ? " / √d_k" : ""}` : "Trọng số softmax theo hàng";
  return `${what}, d_k = ${String(dk)}${causal ? ", có mask nhân quả" : ""}. Hàng là query, cột là key.`;
}

type GridProps = { tokens: string[]; values: Matrix; view: View; causal: boolean; caption: string };

function Grid({ tokens, values, view, causal, caption }: GridProps) {
  return (
    // Focusable so keyboard users can scroll it on a narrow screen.
    <div className={styles.scroll} role="region" aria-label="Ma trận attention" tabIndex={0}>
      <table className={styles.table}>
        <caption className={styles.caption}>{caption}</caption>
        <thead>
          <tr>
            <td className={styles.corner}>
              <span className={styles.axis}>query ↓ key →</span>
            </td>
            {tokens.map((t, j) => (
              <th key={j} scope="col">
                {t}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {values.map((row, i) => (
            <tr key={i}>
              <th scope="row">{tokens[i]}</th>
              {row.map((x, j) => (
                <Cell key={j} value={x} view={view} masked={causal && j > i} />
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Cell({ value, view, masked }: { value: number; view: View; masked: boolean }) {
  if (masked) {
    // A score of −∞ becomes a weight of exactly 0; both views show the cell as hidden.
    return (
      <td className={cx(styles.cell, styles.masked)}>
        <span aria-hidden="true">{view === "scores" ? "−∞" : "0"}</span>
        <span className="visually-hidden">bị mask</span>
      </td>
    );
  }
  if (view === "scores") return <td className={styles.cell}>{formatShort(round2(value))}</td>;
  // The weight sets the cell's ink between paper (0) and full text colour (1), skipping the unreadable middle.
  const style = { "--weight": `${inkFor(value).toFixed(1)}%` } as CSSProperties;
  return (
    <td className={cx(styles.cell, styles.weight, value > 0.5 && styles.dark)} style={style}>
      {formatShort(round2(value))}
    </td>
  );
}
