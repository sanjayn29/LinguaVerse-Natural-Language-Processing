export type Vector = number[];
export type Matrix = number[][];

export const EPS = 1e-12;

export function assertFinite(n: number, label = 'value'): number {
  if (!Number.isFinite(n)) throw new Error(`${label} must be a finite number`);
  return n;
}

export function sum(v: readonly number[]): number {
  let s = 0;
  for (const x of v) s += x;
  return s;
}

export function mean(v: readonly number[]): number {
  return v.length === 0 ? 0 : sum(v) / v.length;
}

export function dot(a: readonly number[], b: readonly number[]): number {
  if (a.length !== b.length) throw new Error(`Dimension mismatch: ${a.length} vs ${b.length}`);
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

export function norm(a: readonly number[]): number {
  return Math.sqrt(dot(a, a));
}

/** Cosine similarity. Returns 0 when either vector is the zero vector (undefined angle). */
export function cosine(a: readonly number[], b: readonly number[]): number {
  const na = norm(a);
  const nb = norm(b);
  if (na < EPS || nb < EPS) return 0;
  return Math.max(-1, Math.min(1, dot(a, b) / (na * nb)));
}

export function add(a: readonly number[], b: readonly number[]): Vector {
  if (a.length !== b.length) throw new Error('Dimension mismatch');
  return a.map((x, i) => x + b[i]);
}
export function sub(a: readonly number[], b: readonly number[]): Vector {
  if (a.length !== b.length) throw new Error('Dimension mismatch');
  return a.map((x, i) => x - b[i]);
}
export function scale(a: readonly number[], k: number): Vector {
  return a.map((x) => x * k);
}
export function l2normalize(a: readonly number[]): Vector {
  const n = norm(a);
  return n < EPS ? a.map(() => 0) : a.map((x) => x / n);
}

/** Numerically stable softmax (subtracts the max before exponentiating). */
export function softmax(logits: readonly number[]): Vector {
  if (logits.length === 0) return [];
  const finite = logits.filter((x) => x !== -Infinity);
  if (finite.length === 0) return logits.map(() => 1 / logits.length);
  const m = Math.max(...finite);
  const exps = logits.map((x) => (x === -Infinity ? 0 : Math.exp(x - m)));
  const s = sum(exps);
  return exps.map((e) => e / s);
}

export function logSumExp(v: readonly number[]): number {
  if (v.length === 0) return -Infinity;
  const m = Math.max(...v);
  if (m === -Infinity) return -Infinity;
  return m + Math.log(sum(v.map((x) => Math.exp(x - m))));
}

export function argmax(v: readonly number[]): number {
  let best = 0;
  for (let i = 1; i < v.length; i++) if (v[i] > v[best]) best = i;
  return best;
}

export function shape(m: Matrix): [number, number] {
  return [m.length, m[0]?.length ?? 0];
}

export function validateMatrix(m: Matrix, label = 'matrix'): void {
  if (!Array.isArray(m) || m.length === 0) throw new Error(`${label} is empty`);
  const c = m[0].length;
  for (const row of m) {
    if (row.length !== c) throw new Error(`${label} has ragged rows`);
    for (const x of row) if (!Number.isFinite(x)) throw new Error(`${label} contains a non-finite value`);
  }
}

export function matmul(a: Matrix, b: Matrix): Matrix {
  const [ar, ac] = shape(a);
  const [br, bc] = shape(b);
  if (ac !== br) throw new Error(`Cannot multiply ${ar}×${ac} by ${br}×${bc}`);
  const out: Matrix = Array.from({ length: ar }, () => new Array(bc).fill(0));
  for (let i = 0; i < ar; i++)
    for (let k = 0; k < ac; k++) {
      const aik = a[i][k];
      if (aik === 0) continue;
      for (let j = 0; j < bc; j++) out[i][j] += aik * b[k][j];
    }
  return out;
}

export function matvec(m: Matrix, v: Vector): Vector {
  return m.map((row) => dot(row, v));
}

export function transpose(m: Matrix): Matrix {
  const [r, c] = shape(m);
  return Array.from({ length: c }, (_, j) => Array.from({ length: r }, (_, i) => m[i][j]));
}

export function zeros(r: number, c: number): Matrix {
  return Array.from({ length: r }, () => new Array(c).fill(0));
}

export function matAdd(a: Matrix, b: Matrix): Matrix {
  return a.map((row, i) => row.map((x, j) => x + b[i][j]));
}

export function sigmoid(x: number): number {
  if (x >= 0) return 1 / (1 + Math.exp(-x));
  const e = Math.exp(x);
  return e / (1 + e);
}

export function relu(x: number): number {
  return x > 0 ? x : 0;
}

/** GELU, tanh approximation (Hendrycks & Gimpel). */
export function gelu(x: number): number {
  return 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x ** 3)));
}

export function round(x: number, digits = 4): number {
  const f = 10 ** digits;
  return Math.round(x * f) / f;
}

export function fmt(x: number, digits = 3): string {
  if (!Number.isFinite(x)) return x > 0 ? '∞' : x < 0 ? '−∞' : 'NaN';
  return x.toFixed(digits);
}

/**
 * Principal component analysis via power iteration with deflation.
 * Deterministic: initial vectors are seeded.
 */
export function pca(data: Matrix, k: number, iterations = 200): { projected: Matrix; components: Matrix; explained: number[] } {
  const n = data.length;
  if (n === 0) return { projected: [], components: [], explained: [] };
  const d = data[0].length;
  const mu = new Array(d).fill(0);
  for (const row of data) for (let j = 0; j < d; j++) mu[j] += row[j] / n;
  const X = data.map((row) => row.map((x, j) => x - mu[j]));
  // covariance d×d
  const C = zeros(d, d);
  for (const row of X)
    for (let i = 0; i < d; i++) {
      if (row[i] === 0) continue;
      for (let j = 0; j < d; j++) C[i][j] += (row[i] * row[j]) / Math.max(1, n - 1);
    }
  const totalVar = C.reduce((s, r, i) => s + r[i], 0);
  const comps: Matrix = [];
  const explained: number[] = [];
  const kk = Math.min(k, d);
  for (let c = 0; c < kk; c++) {
    let v = Array.from({ length: d }, (_, i) => Math.sin(i * 12.9898 + c * 78.233) + 1.5);
    v = l2normalize(v);
    let lambda = 0;
    for (let it = 0; it < iterations; it++) {
      const w = matvec(C, v);
      const nw = norm(w);
      if (nw < EPS) break;
      v = w.map((x) => x / nw);
      lambda = nw;
    }
    comps.push(v);
    explained.push(totalVar > EPS ? lambda / totalVar : 0);
    for (let i = 0; i < d; i++) for (let j = 0; j < d; j++) C[i][j] -= lambda * v[i] * v[j];
  }
  while (comps.length < k) {
    comps.push(new Array(d).fill(0));
    explained.push(0);
  }
  const projected = X.map((row) => comps.map((cv) => dot(row, cv)));
  return { projected, components: comps, explained };
}
