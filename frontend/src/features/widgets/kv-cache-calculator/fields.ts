/**
 * The calculator's text fields: what the learner typed, and the parsed configuration or one error per field.
 * Kept apart from the component so the validation rules are tested without rendering.
 */
import type { AttentionConfig, Preset } from "../kvcache";

export type FieldId = "layers" | "heads" | "kvHeads" | "headDim" | "latentDim" | "ropeDim" | "window" | "seqLen" | "batch" | "budget";

export type Fields = Readonly<Record<FieldId, string>>;

export type Parsed = {
  config: AttentionConfig;
  window: number | null;
  seqLen: number;
  batch: number;
  budgetGiB: number;
};

export type ParseResult = { ok: true; value: Parsed } | { ok: false; errors: Partial<Record<FieldId, string>> };

/** Inclusive bounds per integer field; generous, only there to keep the numbers meaningful. */
export const LIMITS: Readonly<Record<Exclude<FieldId, "budget">, readonly [number, number]>> = {
  layers: [1, 1000],
  heads: [1, 1024],
  kvHeads: [1, 1024],
  headDim: [1, 4096],
  latentDim: [1, 65536],
  ropeDim: [0, 4096],
  window: [0, 100_000_000],
  seqLen: [1, 100_000_000],
  batch: [1, 1_000_000],
};
export const MAX_BUDGET_GIB = 100_000;

export function fieldsFrom(preset: Preset, seqLen: number, batch: number, budgetGiB: number): Fields {
  const c = preset.config;
  return {
    layers: String(c.layers),
    heads: String(c.heads),
    kvHeads: c.kind === "standard" ? String(c.kvHeads) : String(c.heads),
    headDim: String(c.headDim),
    latentDim: c.kind === "mla" ? String(c.latentDim) : "512",
    ropeDim: c.kind === "mla" ? String(c.ropeDim) : "64",
    window: String(preset.window ?? 0),
    seqLen: String(seqLen),
    batch: String(batch),
    budget: String(budgetGiB).replace(".", ","),
  };
}

function integer(text: string, [lo, hi]: readonly [number, number]): number | string {
  // Spaces, underscores and well-formed dot grouping ("131.072", as in the lessons) are allowed;
  // any other dot is a decimal point, so "1.5" is an error rather than 15.
  const t = text.trim().replace(/[\s_]/g, "");
  if (!/^\d+$/.test(t) && !/^\d{1,3}(\.\d{3})+$/.test(t)) return "Nhập một số nguyên.";
  const v = Number(t.replace(/\./g, ""));
  if (v < lo || v > hi) return `Trong khoảng ${String(lo)} tới ${String(hi)}.`;
  return v;
}

function decimal(text: string): number | string {
  const t = text.trim().replace(",", ".");
  if (!/^\d+(\.\d+)?$/.test(t)) return "Nhập một số, ví dụ 60 hoặc 12,5.";
  const v = Number(t);
  if (v <= 0 || v > MAX_BUDGET_GIB) return `Lớn hơn 0 và không quá ${String(MAX_BUDGET_GIB)}.`;
  return v;
}

/** The fields that matter for this kind of attention, in display order. */
export function fieldsFor(kind: AttentionConfig["kind"]): Exclude<FieldId, "seqLen" | "batch" | "budget">[] {
  return kind === "mla" ? ["layers", "heads", "headDim", "latentDim", "ropeDim"] : ["layers", "heads", "kvHeads", "headDim", "window"];
}

export function parseFields(kind: AttentionConfig["kind"], fields: Fields): ParseResult {
  const errors: Partial<Record<FieldId, string>> = {};
  const n: Partial<Record<FieldId, number>> = {};
  for (const id of [...fieldsFor(kind), "seqLen", "batch"] as const) {
    const v = integer(fields[id], LIMITS[id]);
    if (typeof v === "string") errors[id] = v;
    else n[id] = v;
  }
  const budget = decimal(fields.budget);
  if (typeof budget === "string") errors.budget = budget;

  const { layers, heads, kvHeads, headDim, latentDim, ropeDim, window, seqLen, batch } = n;
  if (kind === "standard" && heads !== undefined && kvHeads !== undefined && heads % kvHeads !== 0) {
    errors.kvHeads = "Số query head phải chia hết cho số KV head.";
  }
  if (
    Object.keys(errors).length > 0 ||
    typeof budget === "string" ||
    layers === undefined ||
    heads === undefined ||
    headDim === undefined ||
    seqLen === undefined ||
    batch === undefined
  ) {
    return { ok: false, errors };
  }
  const config: AttentionConfig =
    kind === "mla"
      ? { kind, layers, heads, headDim, latentDim: latentDim ?? 0, ropeDim: ropeDim ?? 0 }
      : { kind, layers, heads, kvHeads: kvHeads ?? heads, headDim };
  return { ok: true, value: { config, window: kind === "standard" && window ? window : null, seqLen, batch, budgetGiB: budget } };
}

export const FIELD_LABELS: Readonly<Record<FieldId, string>> = {
  layers: "Số layer",
  heads: "Query head",
  kvHeads: "KV head",
  headDim: "Head dim",
  latentDim: "Latent d_c",
  ropeDim: "RoPE key dim",
  window: "Sliding window",
  seqLen: "Độ dài ngữ cảnh",
  batch: "Batch",
  budget: "Bộ nhớ cho cache",
};

export const FIELD_HINTS: Partial<Record<FieldId, string>> = {
  window: "0 = không có",
};

export const FIELD_SUFFIX: Partial<Record<FieldId, string>> = {
  window: "token",
  seqLen: "token",
  budget: "GiB",
};
