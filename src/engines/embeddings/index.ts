import { cosine, dot, pca, sigmoid, add, sub, type Matrix } from '../../utils/math';
import { createRng } from '../../utils/random';
import { basicTokens } from '../preprocessing';
import { sentenceTokenize } from '../tokenization';

export type W2VArchitecture = 'skipgram' | 'cbow';

export interface W2VOptions {
  architecture: W2VArchitecture;
  dim: number;
  window: number;
  negative: number;
  epochs: number;
  learningRate: number;
  minCount: number;
  seed: number;
  removeStopWords?: boolean;
}

export const DEFAULT_W2V: W2VOptions = { architecture: 'skipgram', dim: 16, window: 2, negative: 5, epochs: 60, learningRate: 0.05, minCount: 1, seed: 7 };

export interface W2VModel {
  vocab: string[];
  index: Map<string, number>;
  counts: number[];
  W: Matrix; // input (word) embeddings — what we visualize
  C: Matrix; // output (context) embeddings
  lossHistory: number[];
  options: W2VOptions;
  pairsPerEpoch: number;
}

/**
 * Word2Vec with negative sampling (Mikolov et al., 2013), trained with plain SGD.
 * Negative samples are drawn from the unigram distribution raised to the 3/4 power.
 * Loss per positive pair: −log σ(c·w) − Σ_neg log σ(−n·w)
 */
export function trainWord2Vec(corpus: string, opts: W2VOptions, onEpoch?: (epoch: number, loss: number) => void): W2VModel {
  const rng = createRng(opts.seed);
  const sentences = sentenceTokenize(corpus).map((s) => basicTokens(s, opts.removeStopWords));
  const freq = new Map<string, number>();
  for (const s of sentences) for (const w of s) freq.set(w, (freq.get(w) ?? 0) + 1);
  const vocab = [...freq.entries()].filter(([, c]) => c >= opts.minCount).sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1)).map(([w]) => w);
  const index = new Map(vocab.map((w, i) => [w, i]));
  const counts = vocab.map((w) => freq.get(w) ?? 0);
  const V = vocab.length;
  const d = opts.dim;
  const W: Matrix = Array.from({ length: V }, () => Array.from({ length: d }, () => (rng() - 0.5) / d));
  const C: Matrix = Array.from({ length: V }, () => new Array(d).fill(0));
  // unigram^0.75 table
  const pow = counts.map((c) => Math.pow(c, 0.75));
  const total = pow.reduce((a, b) => a + b, 0);
  const cdf: number[] = [];
  pow.reduce((acc, p, i) => ((cdf[i] = acc + p / total), cdf[i]), 0);
  const drawNeg = () => {
    const r = rng();
    let lo = 0;
    let hi = cdf.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (cdf[mid] < r) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  };
  const ids = sentences.map((s) => s.map((w) => index.get(w)).filter((x): x is number => x !== undefined));
  const lossHistory: number[] = [];
  let pairsPerEpoch = 0;
  if (V < 2) return { vocab, index, counts, W, C, lossHistory, options: opts, pairsPerEpoch };

  const grad = new Array(d).fill(0);
  const update = (h: number[], target: number, lr: number): number => {
    // returns loss; accumulates gradient wrt h into `grad`, updates C
    let loss = 0;
    const samples: Array<[number, number]> = [[target, 1]];
    for (let k = 0; k < opts.negative; k++) {
      const n = drawNeg();
      if (n !== target) samples.push([n, 0]);
    }
    for (const [j, label] of samples) {
      const s = sigmoid(dot(h, C[j]));
      loss += label ? -Math.log(Math.max(s, 1e-10)) : -Math.log(Math.max(1 - s, 1e-10));
      const g = (label - s) * lr;
      for (let i = 0; i < d; i++) {
        grad[i] += g * C[j][i];
        C[j][i] += g * h[i];
      }
    }
    return loss;
  };

  for (let epoch = 0; epoch < opts.epochs; epoch++) {
    const lr = opts.learningRate * Math.max(0.0001, 1 - epoch / opts.epochs);
    let loss = 0;
    let pairs = 0;
    for (const s of ids)
      for (let pos = 0; pos < s.length; pos++) {
        const ctx: number[] = [];
        for (let o = -opts.window; o <= opts.window; o++) if (o !== 0 && s[pos + o] !== undefined) ctx.push(s[pos + o]);
        if (ctx.length === 0) continue;
        if (opts.architecture === 'skipgram') {
          for (const c of ctx) {
            grad.fill(0);
            loss += update(W[s[pos]], c, lr);
            for (let i = 0; i < d; i++) W[s[pos]][i] += grad[i];
            pairs++;
          }
        } else {
          const h = new Array(d).fill(0);
          for (const c of ctx) for (let i = 0; i < d; i++) h[i] += W[c][i] / ctx.length;
          grad.fill(0);
          loss += update(h, s[pos], lr);
          for (const c of ctx) for (let i = 0; i < d; i++) W[c][i] += grad[i] / ctx.length;
          pairs++;
        }
      }
    pairsPerEpoch = pairs;
    const avg = pairs ? loss / pairs : 0;
    lossHistory.push(avg);
    onEpoch?.(epoch, avg);
  }
  return { vocab, index, counts, W, C, lossHistory, options: opts, pairsPerEpoch };
}

export interface EmbeddingSpace {
  words: string[];
  vectors: Matrix;
  source: string;
}

export function nearestNeighbors(space: EmbeddingSpace, query: number[], k = 8, exclude: string[] = []): Array<{ word: string; similarity: number }> {
  const ex = new Set(exclude);
  return space.words
    .map((w, i) => ({ word: w, similarity: cosine(query, space.vectors[i]) }))
    .filter((x) => !ex.has(x.word))
    .sort((a, b) => b.similarity - a.similarity)
    .slice(0, k);
}

export function vectorOf(space: EmbeddingSpace, word: string): number[] | null {
  const i = space.words.indexOf(word.toLowerCase());
  return i < 0 ? null : space.vectors[i];
}

/** a − b + c, nearest neighbours excluding the three input words (standard 3CosAdd evaluation). */
export function analogy(space: EmbeddingSpace, a: string, b: string, c: string, k = 5): { result: Array<{ word: string; similarity: number }>; missing: string[] } {
  const va = vectorOf(space, a);
  const vb = vectorOf(space, b);
  const vc = vectorOf(space, c);
  const missing = [[a, va], [b, vb], [c, vc]].filter(([, v]) => !v).map(([w]) => w as string);
  if (!va || !vb || !vc) return { result: [], missing };
  const q = add(sub(va, vb), vc);
  return { result: nearestNeighbors(space, q, k, [a, b, c].map((w) => w.toLowerCase())), missing };
}

export function project(space: EmbeddingSpace, dims: 2 | 3): { points: Matrix; explained: number[] } {
  if (space.vectors.length === 0) return { points: [], explained: [] };
  const { projected, explained } = pca(space.vectors, dims);
  return { points: projected, explained };
}

export function modelToSpace(m: W2VModel): EmbeddingSpace {
  return { words: m.vocab, vectors: m.W, source: `Word2Vec ${m.options.architecture === 'skipgram' ? 'Skip-Gram' : 'CBOW'} with negative sampling, ${m.options.dim}-d, trained in your browser` };
}
