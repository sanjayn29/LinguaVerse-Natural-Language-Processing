/** Mulberry32 — small, fast, deterministic PRNG. */
export function createRng(seed: number): () => number {
  let a = (seed >>> 0) || 0x9e3779b9;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function shuffle<T>(arr: readonly T[], rng: () => number): T[] {
  const a = arr.slice();
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

/** Approximately normal samples via Box–Muller. */
export function gaussian(rng: () => number, std = 1): number {
  const u = Math.max(rng(), 1e-12);
  const v = rng();
  return std * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

export function randomMatrix(rows: number, cols: number, rng: () => number, std = 0.5): number[][] {
  return Array.from({ length: rows }, () => Array.from({ length: cols }, () => gaussian(rng, std)));
}

/** Sample an index from a probability distribution. */
export function sampleIndex(probs: readonly number[], rng: () => number): number {
  const r = rng();
  let acc = 0;
  for (let i = 0; i < probs.length; i++) {
    acc += probs[i];
    if (r < acc) return i;
  }
  // floating point fallthrough: return the last index with non-zero mass
  for (let i = probs.length - 1; i >= 0; i--) if (probs[i] > 0) return i;
  return 0;
}
