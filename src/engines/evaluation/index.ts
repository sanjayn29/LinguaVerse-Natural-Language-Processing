import { makeTracer, type Trace } from '../../types/trace';
import { basicTokens } from '../preprocessing';
import { ngrams } from '../vectorization';

export interface ConfusionMatrix {
  labels: string[];
  matrix: number[][]; // [actual][predicted]
}

export function confusionMatrix(actual: string[], predicted: string[], labels?: string[]): ConfusionMatrix {
  if (actual.length !== predicted.length) throw new Error(`Actual (${actual.length}) and predicted (${predicted.length}) label lists must have the same length`);
  const ls = labels ?? [...new Set([...actual, ...predicted])].sort();
  const idx = new Map(ls.map((l, i) => [l, i]));
  const matrix = ls.map(() => new Array(ls.length).fill(0));
  actual.forEach((a, i) => {
    const r = idx.get(a);
    const c = idx.get(predicted[i]);
    if (r === undefined || c === undefined) throw new Error(`Unknown label "${r === undefined ? a : predicted[i]}"`);
    matrix[r][c]++;
  });
  return { labels: ls, matrix };
}

const safeDiv = (a: number, b: number) => (b === 0 ? 0 : a / b);

export interface ClassMetrics {
  label: string;
  tp: number;
  fp: number;
  fn: number;
  tn: number;
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface ClassificationReport {
  perClass: ClassMetrics[];
  accuracy: number;
  macro: { precision: number; recall: number; f1: number };
  micro: { precision: number; recall: number; f1: number };
  weighted: { precision: number; recall: number; f1: number };
  total: number;
}

/** Per-class precision/recall/F1. Undefined ratios (0/0) are reported as 0, matching scikit-learn's zero_division=0. */
export function classificationReport(cm: ConfusionMatrix): ClassificationReport {
  const n = cm.labels.length;
  const total = cm.matrix.flat().reduce((a, b) => a + b, 0);
  const perClass: ClassMetrics[] = cm.labels.map((label, i) => {
    const tp = cm.matrix[i][i];
    const fp = cm.matrix.reduce((s, row, r) => s + (r !== i ? row[i] : 0), 0);
    const fn = cm.matrix[i].reduce((s, v, c) => s + (c !== i ? v : 0), 0);
    const tn = total - tp - fp - fn;
    const precision = safeDiv(tp, tp + fp);
    const recall = safeDiv(tp, tp + fn);
    const f1 = safeDiv(2 * precision * recall, precision + recall);
    return { label, tp, fp, fn, tn, precision, recall, f1, support: tp + fn };
  });
  const correct = cm.matrix.reduce((s, row, i) => s + row[i], 0);
  const avg = (k: 'precision' | 'recall' | 'f1') => safeDiv(perClass.reduce((s, c) => s + c[k], 0), n);
  const wavg = (k: 'precision' | 'recall' | 'f1') => safeDiv(perClass.reduce((s, c) => s + c[k] * c.support, 0), total);
  const TP = perClass.reduce((s, c) => s + c.tp, 0);
  const FP = perClass.reduce((s, c) => s + c.fp, 0);
  const FN = perClass.reduce((s, c) => s + c.fn, 0);
  const microP = safeDiv(TP, TP + FP);
  const microR = safeDiv(TP, TP + FN);
  return {
    perClass,
    accuracy: safeDiv(correct, total),
    macro: { precision: avg('precision'), recall: avg('recall'), f1: avg('f1') },
    micro: { precision: microP, recall: microR, f1: safeDiv(2 * microP * microR, microP + microR) },
    weighted: { precision: wavg('precision'), recall: wavg('recall'), f1: wavg('f1') },
    total,
  };
}

/* --------------------------------- BLEU --------------------------------- */

export interface BleuResult {
  precisions: Array<{ n: number; matched: number; total: number; p: number }>;
  brevityPenalty: number;
  candidateLength: number;
  referenceLength: number;
  bleu: number;
  smoothing: 'none' | 'add-one';
}

function countNgrams(tokens: string[], n: number): Map<string, number> {
  const m = new Map<string, number>();
  for (const g of ngrams(tokens, n)) m.set(g, (m.get(g) ?? 0) + 1);
  return m;
}

/**
 * Sentence-level BLEU (Papineni et al., 2002) with clipped (modified) n-gram precision, uniform weights,
 * brevity penalty BP = 1 if c > r else exp(1 − r/c), using the closest reference length.
 * Tokenization: lowercase, punctuation removed, whitespace split.
 * Smoothing 'add-one' adds 1 to numerator and denominator for n > 1 (Lin & Och 2004 style), avoiding a zero score
 * for short sentences; 'none' is the original corpus formulation applied to one sentence.
 */
export function bleu(candidate: string, references: string[], maxN = 4, smoothing: 'none' | 'add-one' = 'none'): BleuResult {
  const cand = basicTokens(candidate);
  const refs = references.map((r) => basicTokens(r)).filter((r) => r.length > 0);
  const precisions: BleuResult['precisions'] = [];
  for (let n = 1; n <= maxN; n++) {
    const cc = countNgrams(cand, n);
    const maxRef = new Map<string, number>();
    for (const r of refs) for (const [g, c] of countNgrams(r, n)) maxRef.set(g, Math.max(maxRef.get(g) ?? 0, c));
    let matched = 0;
    let total = 0;
    for (const [g, c] of cc) {
      matched += Math.min(c, maxRef.get(g) ?? 0);
      total += c;
    }
    const smooth = smoothing === 'add-one' && n > 1;
    const p = smooth ? (matched + 1) / (total + 1) : total === 0 ? 0 : matched / total;
    precisions.push({ n, matched, total, p });
  }
  const c = cand.length;
  const r = refs.length ? refs.map((x) => x.length).reduce((best, len) => (Math.abs(len - c) < Math.abs(best - c) || (Math.abs(len - c) === Math.abs(best - c) && len < best) ? len : best)) : 0;
  const bp = c === 0 ? 0 : c > r ? 1 : Math.exp(1 - r / c);
  const anyZero = precisions.some((p) => p.p === 0);
  const score = anyZero || c === 0 ? 0 : bp * Math.exp(precisions.reduce((s, p) => s + Math.log(p.p), 0) / maxN);
  return { precisions, brevityPenalty: bp, candidateLength: c, referenceLength: r, bleu: score, smoothing };
}

/* --------------------------------- ROUGE -------------------------------- */

export interface RougeScore {
  precision: number;
  recall: number;
  f1: number;
  overlap: number;
  candidateCount: number;
  referenceCount: number;
}

export function rougeN(candidate: string, reference: string, n: number): RougeScore {
  const c = countNgrams(basicTokens(candidate), n);
  const r = countNgrams(basicTokens(reference), n);
  let overlap = 0;
  for (const [g, cnt] of c) overlap += Math.min(cnt, r.get(g) ?? 0);
  const cc = [...c.values()].reduce((a, b) => a + b, 0);
  const rc = [...r.values()].reduce((a, b) => a + b, 0);
  const precision = safeDiv(overlap, cc);
  const recall = safeDiv(overlap, rc);
  return { precision, recall, f1: safeDiv(2 * precision * recall, precision + recall), overlap, candidateCount: cc, referenceCount: rc };
}

export function lcs(a: string[], b: string[]): { length: number; sequence: string[] } {
  const dp = Array.from({ length: a.length + 1 }, () => new Array(b.length + 1).fill(0));
  for (let i = 1; i <= a.length; i++) for (let j = 1; j <= b.length; j++) dp[i][j] = a[i - 1] === b[j - 1] ? dp[i - 1][j - 1] + 1 : Math.max(dp[i - 1][j], dp[i][j - 1]);
  const seq: string[] = [];
  let i = a.length;
  let j = b.length;
  while (i > 0 && j > 0) {
    if (a[i - 1] === b[j - 1]) {
      seq.unshift(a[i - 1]);
      i--;
      j--;
    } else if (dp[i - 1][j] >= dp[i][j - 1]) i--;
    else j--;
  }
  return { length: dp[a.length][b.length], sequence: seq };
}

/** ROUGE-L (sentence-level, F-measure with β = 1). */
export function rougeL(candidate: string, reference: string): RougeScore & { lcs: string[] } {
  const c = basicTokens(candidate);
  const r = basicTokens(reference);
  const { length, sequence } = lcs(c, r);
  const precision = safeDiv(length, c.length);
  const recall = safeDiv(length, r.length);
  return { precision, recall, f1: safeDiv(2 * precision * recall, precision + recall), overlap: length, candidateCount: c.length, referenceCount: r.length, lcs: sequence };
}

export function exactMatch(a: string, b: string): boolean {
  return basicTokens(a).join(' ') === basicTokens(b).join(' ');
}

/** SQuAD-style token-level F1. */
export function tokenF1(prediction: string, truth: string): number {
  const p = basicTokens(prediction);
  const t = basicTokens(truth);
  const tc = new Map<string, number>();
  for (const x of t) tc.set(x, (tc.get(x) ?? 0) + 1);
  let common = 0;
  for (const x of p) {
    const c = tc.get(x) ?? 0;
    if (c > 0) {
      common++;
      tc.set(x, c - 1);
    }
  }
  const precision = safeDiv(common, p.length);
  const recall = safeDiv(common, t.length);
  return safeDiv(2 * precision * recall, precision + recall);
}

export interface BleuTraceState {
  n: number;
  candidate: string[];
  references: string[][];
  matchedNgrams: string[];
  unmatchedNgrams: string[];
  partial?: BleuResult;
}

export function bleuTrace(candidate: string, references: string[], maxN = 4, smoothing: 'none' | 'add-one' = 'none'): Trace<BleuTraceState> {
  const t = makeTracer<BleuTraceState>();
  const cand = basicTokens(candidate);
  const refs = references.map((r) => basicTokens(r));
  const result = bleu(candidate, references, maxN, smoothing);
  t.push({ title: 'Tokenize', current: { n: 0, candidate: cand, references: refs, matchedNgrams: [], unmatchedNgrams: [] }, explanation: 'Candidate and references are lowercased, punctuation removed and split on whitespace.', codeLine: 1 });
  for (let n = 1; n <= maxN; n++) {
    const cc = countNgrams(cand, n);
    const maxRef = new Map<string, number>();
    for (const r of refs) for (const [g, c] of countNgrams(r, n)) maxRef.set(g, Math.max(maxRef.get(g) ?? 0, c));
    const matched: string[] = [];
    const unmatched: string[] = [];
    for (const [g, c] of cc) {
      const m = Math.min(c, maxRef.get(g) ?? 0);
      for (let k = 0; k < m; k++) matched.push(g);
      for (let k = m; k < c; k++) unmatched.push(g);
    }
    const p = result.precisions[n - 1];
    t.push({
      title: `${n}-gram precision`,
      current: { n, candidate: cand, references: refs, matchedNgrams: matched, unmatchedNgrams: unmatched },
      operation: `p_${n} = ${p.matched}${smoothing === 'add-one' && n > 1 ? '+1' : ''} / ${p.total}${smoothing === 'add-one' && n > 1 ? '+1' : ''} = ${p.p.toFixed(4)}`,
      explanation: 'Each candidate n-gram counts as matched at most as many times as it appears in any single reference (clipping prevents rewarding repetition).',
      codeLine: 2 + n,
      metrics: { [`p${n}`]: p.p },
    });
  }
  t.push({
    title: 'Brevity penalty',
    current: { n: 0, candidate: cand, references: refs, matchedNgrams: [], unmatchedNgrams: [] },
    operation: result.candidateLength > result.referenceLength ? `c=${result.candidateLength} > r=${result.referenceLength} → BP = 1` : `BP = exp(1 − r/c) = exp(1 − ${result.referenceLength}/${result.candidateLength}) = ${result.brevityPenalty.toFixed(4)}`,
    explanation: 'Precision alone would reward very short outputs, so short candidates are penalized.',
    codeLine: 7,
    metrics: { bp: result.brevityPenalty },
  });
  t.push({
    title: 'BLEU score',
    current: { n: 0, candidate: cand, references: refs, matchedNgrams: [], unmatchedNgrams: [], partial: result },
    operation: `BLEU = BP · exp(Σ ¼ log p_n) = ${result.bleu.toFixed(4)}`,
    explanation: result.precisions.some((p) => p.p === 0) ? 'At least one n-gram precision is zero, so the geometric mean (and BLEU) is zero. Try add-one smoothing.' : 'Geometric mean of the clipped precisions, times the brevity penalty.',
    output: result.bleu,
    codeLine: 8,
    metrics: { bleu: result.bleu },
  });
  return t.steps;
}

/* ---------------------------- Retrieval metrics ---------------------------- */

export function precisionAtK(retrieved: string[], relevant: Set<string>, k: number): number {
  const top = retrieved.slice(0, k);
  return k === 0 ? 0 : top.filter((d) => relevant.has(d)).length / k;
}
export function recallAtK(retrieved: string[], relevant: Set<string>, k: number): number {
  if (relevant.size === 0) return 0;
  return retrieved.slice(0, k).filter((d) => relevant.has(d)).length / relevant.size;
}
export function reciprocalRank(retrieved: string[], relevant: Set<string>): number {
  const i = retrieved.findIndex((d) => relevant.has(d));
  return i < 0 ? 0 : 1 / (i + 1);
}
