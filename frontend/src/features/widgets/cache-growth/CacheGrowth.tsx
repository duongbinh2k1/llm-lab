import { useEffect, useState } from "react";
import { cx } from "@/shared/lib/cx";
import { Button, Slider } from "@/shared/ui";
import type { WidgetProps } from "../contract";
import { bytesPerToken, formatBytes, formatCount, requirePreset } from "../kvcache";
import { cacheLength, stepWork, totalWork, type Work } from "./growth";
import styles from "./CacheGrowth.module.css";

const STEP_MS = 900;
const PER_TOKEN = bytesPerToken(requirePreset("llama-3-8b").config, "bf16");

type Shape = { prompt: number; generate: number; layers: number };

function intIn(v: unknown, lo: number, hi: number, fallback: number): number {
  return typeof v === "number" && Number.isInteger(v) && v >= lo && v <= hi ? v : fallback;
}

/** Props are content, written by hand: anything unusable falls back to a default instead of breaking the lesson. */
function shapeFrom(props: WidgetProps["props"]): Shape {
  return { prompt: intIn(props.prompt, 1, 8, 4), generate: intIn(props.generate, 2, 12, 8), layers: intIn(props.layers, 1, 4, 2) };
}

/** `:::widget cache-growth {"prompt": 4, "generate": 8, "layers": 2}`: all props optional. */
export function CacheGrowth({ props }: WidgetProps) {
  const [shape] = useState(() => shapeFrom(props));
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  const last = shape.generate - 1;
  // Derived, not stored: playback stops by itself on the last step.
  const running = playing && step < last;

  useEffect(() => {
    if (!running) return;
    const timer = window.setInterval(() => {
      setStep((s) => Math.min(s + 1, last));
    }, STEP_MS);
    return () => {
      window.clearInterval(timer);
    };
  }, [running, last]);

  const play = () => {
    if (running) {
      setPlaying(false);
      return;
    }
    if (step === last) setStep(0);
    setPlaying(true);
  };

  return (
    <div className={styles.root}>
      <div className={styles.controls}>
        <div className={styles.slider}>
          <Slider
            label="Bước"
            value={step}
            min={0}
            max={last}
            format={(s) => (s === 0 ? "prefill" : `decode ${String(s)}`)}
            onChange={(s) => {
              setPlaying(false);
              setStep(s);
            }}
          />
        </div>
        <Button variant="secondary" onClick={play} aria-pressed={running}>
          {running ? "Dừng" : step === last ? "Chạy lại" : "Chạy"}
        </Button>
      </div>

      <Sequence shape={shape} step={step} />
      <Cache shape={shape} step={step} />
      <WorkTable shape={shape} step={step} />
    </div>
  );
}

function Sequence({ shape, step }: { shape: Shape; step: number }) {
  const prompt = Array.from({ length: shape.prompt }, (_, i) => `p${String(i + 1)}`);
  const produced = Array.from({ length: step + 1 }, (_, i) => `g${String(i + 1)}`);
  const fed = (i: number) => (step === 0 ? i < shape.prompt : i === shape.prompt + step - 1);
  return (
    <figure className={styles.figure}>
      <figcaption aria-live="polite">
        {step === 0
          ? `Prefill: cả ${String(shape.prompt)} token prompt đi qua model cùng lúc, sinh ra g1.`
          : `Decode ${String(step)}: chỉ đưa g${String(step)} vào model, sinh ra g${String(step + 1)}.`}
      </figcaption>
      <ol className={styles.tokens}>
        {[...prompt, ...produced].map((t, i) => (
          <li key={t} className={cx(i >= shape.prompt && styles.generated, fed(i) && styles.fed, i === prompt.length + step && styles.fresh)}>
            {t}
          </li>
        ))}
      </ol>
      <p className={styles.legend}>
        <span className={styles.legendItem}>
          <span className={cx(styles.key, styles.fed)} aria-hidden="true" /> đưa vào model ở bước này
        </span>
        <span className={styles.legendItem}>
          <span className={cx(styles.key, styles.fresh)} aria-hidden="true" /> vừa sinh, chưa có trong cache
        </span>
      </p>
    </figure>
  );
}

function Cache({ shape, step }: { shape: Shape; step: number }) {
  const slots = shape.prompt + shape.generate - 1;
  const length = cacheLength(shape.prompt, step);
  const written = (i: number) => (step === 0 ? i < shape.prompt : i === length - 1);
  return (
    <figure className={styles.figure}>
      <figcaption>
        KV cache: {formatCount(length)} token mỗi layer. Với Llama 3 8B (BF16, {formatBytes(PER_TOKEN)} mỗi token) thì
        đã là {formatBytes(length * PER_TOKEN)}.
      </figcaption>
      <div className={styles.layers}>
        {Array.from({ length: shape.layers }, (_, layer) => (
          <div key={layer} className={styles.layer}>
            <span className={styles.layerName}>Layer {layer + 1}</span>
            {(["K", "V"] as const).map((kind) => (
              <div key={kind} className={styles.row}>
                <span className={styles.rowName}>{kind}</span>
                <span className={styles.slots} aria-hidden="true">
                  {Array.from({ length: slots }, (_, i) => (
                    <span key={i} className={cx(styles.slot, i < length && styles.filled, i < length && written(i) && styles.written)} />
                  ))}
                </span>
              </div>
            ))}
            <span className="visually-hidden">
              {`${String(length)} trên ${String(slots)} vị trí K và V đã có; bước này ghi ${step === 0 ? `${String(shape.prompt)} vị trí đầu` : `vị trí ${String(length)}`}.`}
            </span>
          </div>
        ))}
      </div>
    </figure>
  );
}

function WorkTable({ shape, step }: { shape: Shape; step: number }) {
  const now = stepWork(shape.prompt, step);
  const sum = totalWork(shape.prompt, step);
  const rows: { label: string; pick: (w: Work) => number; strong?: boolean }[] = [
    { label: "Vector K, V tính mới, có cache", pick: (w) => w.kvWith, strong: true },
    { label: "Vector K, V tính mới, không cache", pick: (w) => w.kvWithout },
    { label: "Tích q·k, có cache", pick: (w) => w.dotsWith, strong: true },
    { label: "Tích q·k, không cache", pick: (w) => w.dotsWithout },
  ];
  const scale = shape.layers;
  return (
    <div className={styles.scroll} role="region" aria-label="Công việc có và không có cache" tabIndex={0}>
      <table className={styles.table}>
        <caption className={styles.caption}>Công việc, cộng trên {shape.layers} layer (mỗi vector K/V là một cặp phép chiếu)</caption>
        <thead>
          <tr>
            <th scope="col">
              <span className="visually-hidden">Đại lượng</span>
            </th>
            <th scope="col">Bước này</th>
            <th scope="col">Cộng dồn</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.label} className={r.strong ? styles.strong : undefined}>
              <th scope="row">{r.label}</th>
              <td>{formatCount(r.pick(now) * scale)}</td>
              <td>{formatCount(r.pick(sum) * scale)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
