/**
 * KV cache arithmetic shared by the kv-cache-calculator and cache-growth widgets (lesson kv-cache-sizing).
 *
 * Standard attention (MHA, GQA, MQA) caches one key and one value vector per KV head, per layer, per token:
 *   bytes_per_token = 2 × layers × kv_heads × head_dim × bytes_per_element.
 * MLA (DeepSeek-V2/V3) caches one compressed latent plus one shared RoPE key per layer instead.
 */

export type DtypeId = "fp32" | "bf16" | "fp8" | "int4";

export const DTYPES: Readonly<Record<DtypeId, { label: string; bytes: number }>> = {
  fp32: { label: "FP32", bytes: 4 },
  bf16: { label: "BF16", bytes: 2 },
  fp8: { label: "FP8", bytes: 1 },
  int4: { label: "INT4", bytes: 0.5 },
};

export const DTYPE_IDS = Object.keys(DTYPES) as DtypeId[];

export function isDtypeId(v: unknown): v is DtypeId {
  return typeof v === "string" && Object.hasOwn(DTYPES, v);
}

export type StandardAttention = {
  kind: "standard";
  layers: number;
  heads: number; // query heads
  kvHeads: number; // = heads for MHA, 1 for MQA, in between for GQA
  headDim: number;
};

export type LatentAttention = {
  kind: "mla";
  layers: number;
  heads: number;
  headDim: number; // per-head dim of the uncompressed K (non-RoPE part) and V
  latentDim: number; // d_c, the cached compressed KV
  ropeDim: number; // the decoupled RoPE key, also cached, shared by all heads
};

export type AttentionConfig = StandardAttention | LatentAttention;

/** Elements cached per token in one layer. */
export function elementsPerTokenPerLayer(config: AttentionConfig): number {
  return config.kind === "mla" ? config.latentDim + config.ropeDim : 2 * config.kvHeads * config.headDim;
}

export function bytesPerToken(config: AttentionConfig, dtype: DtypeId): number {
  return config.layers * elementsPerTokenPerLayer(config) * DTYPES[dtype].bytes;
}

/** Tokens actually kept per sequence: a sliding window caps the cache at `window` tokens. */
export function cachedTokens(seqLen: number, window: number | null): number {
  return window !== null && window > 0 ? Math.min(seqLen, window) : seqLen;
}

export function cacheBytes(config: AttentionConfig, dtype: DtypeId, seqLen: number, batch: number, window: number | null = null): number {
  return bytesPerToken(config, dtype) * cachedTokens(seqLen, window) * batch;
}

/**
 * What the same model would cache with other attention layouts, for comparison: MHA / GQA / MQA for standard
 * attention, and "MHA with the same heads" for MLA (K = non-RoPE part + RoPE part, V = head_dim, per head).
 */
export function alternatives(config: AttentionConfig): { label: string; elements: number; current: boolean }[] {
  if (config.kind === "mla") {
    const mha = config.heads * (config.headDim + config.ropeDim + config.headDim);
    return [
      { label: `MHA, ${String(config.heads)} KV head`, elements: mha, current: false },
      { label: "MLA (latent + RoPE key)", elements: elementsPerTokenPerLayer(config), current: true },
    ];
  }
  // Distinct KV head counts, largest first: MHA (one per query head), this model's own, MQA (one).
  const counts = [...new Set([config.heads, config.kvHeads, 1])];
  return counts.map((kv) => ({
    label: kv === config.heads ? `MHA, ${String(kv)} KV head` : kv === 1 ? "MQA, 1 KV head" : `GQA, ${String(kv)} KV head`,
    elements: 2 * kv * config.headDim,
    current: kv === config.kvHeads,
  }));
}

export type Preset = { id: string; label: string; config: AttentionConfig; window: number | null };

/** Published configurations (each model's config.json); head_dim = hidden_size / num_attention_heads unless noted. */
export const PRESETS: readonly Preset[] = [
  { id: "llama-3-8b", label: "Llama 3 8B", window: null, config: { kind: "standard", layers: 32, heads: 32, kvHeads: 8, headDim: 128 } },
  { id: "llama-3-70b", label: "Llama 3 70B", window: null, config: { kind: "standard", layers: 80, heads: 64, kvHeads: 8, headDim: 128 } },
  { id: "llama-2-7b", label: "Llama 2 7B (MHA)", window: null, config: { kind: "standard", layers: 32, heads: 32, kvHeads: 32, headDim: 128 } },
  { id: "qwen-2.5-7b", label: "Qwen2.5 7B", window: null, config: { kind: "standard", layers: 28, heads: 28, kvHeads: 4, headDim: 128 } },
  { id: "mistral-7b", label: "Mistral 7B v0.1 (sliding window)", window: 4096, config: { kind: "standard", layers: 32, heads: 32, kvHeads: 8, headDim: 128 } },
  { id: "falcon-7b", label: "Falcon 7B (MQA)", window: null, config: { kind: "standard", layers: 32, heads: 71, kvHeads: 1, headDim: 64 } },
  {
    id: "deepseek-v3",
    label: "DeepSeek-V3 (MLA)",
    window: null,
    config: { kind: "mla", layers: 61, heads: 128, headDim: 128, latentDim: 512, ropeDim: 64 },
  },
];

export function findPreset(id: unknown): Preset | undefined {
  return PRESETS.find((p) => p.id === id);
}

/** A preset the code itself names: a missing one is a programming error, not a content mistake. */
export function requirePreset(id: string): Preset {
  const preset = findPreset(id);
  if (preset === undefined) throw new Error(`unknown KV cache preset ${id}`);
  return preset;
}

const UNITS = ["B", "KiB", "MiB", "GiB", "TiB"] as const;
const BYTES = new Intl.NumberFormat("vi-VN", { maximumFractionDigits: 2 });
const COUNT = new Intl.NumberFormat("vi-VN");

/** Binary units, as memory is sized: 131072 -> "128 KiB", 2^30 -> "1 GiB", 1.5·2^30 -> "1,5 GiB". */
export function formatBytes(bytes: number): string {
  let value = bytes;
  let unit = 0;
  // Compare the value as it will be printed, so 1023,999 KiB becomes 1 MiB rather than "1024 KiB".
  while (Math.round(value * 100) / 100 >= 1024 && unit < UNITS.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return `${BYTES.format(value)} ${UNITS[unit] ?? "B"}`;
}

/** Whole counts with Vietnamese digit grouping: 131072 -> "131.072". */
export function formatCount(n: number): string {
  return COUNT.format(n);
}
