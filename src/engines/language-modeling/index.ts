import { makeTracer, type Trace } from '../../types/trace';
import { createRng, sampleIndex } from '../../utils/random';
import { basicTokens } from '../preprocessing';
import { sentenceTokenize } from '../tokenization';

export const BOS = '<s>';
export const EOS = '</s>';

export type Smoothing = 'none' | 'laplace' | 'add-k';

export interface NGramOptions {
  order: number; // 1, 2 or 3 (any n ≥ 1 supported)
  smoothing: Smoothing;
  k?: number; // for add-k
}

/**
 * N-gram language model trained by maximum likelihood estimation (with optional additive smoothing).
 * Each sentence is padded with (n−1) <s> tokens and one </s>.
 * Vocabulary V includes </s> but not <s> (since <s> is never predicted).
 */
export class NGramModel {
  counts = new Map<string, Map<string, number>>(); // context → next → count
  contextTotals = new Map<string, number>();
  unigrams = new Map<string, number>();
  vocab: string[] = [];
  totalTokens = 0;
  constructor(public opts: NGramOptions) {
    if (!Number.isInteger(opts.order) || opts.order < 1) throw new Error('N-gram order must be a positive integer');
  }

  static sentences(corpus: string): string[][] {
    return sentenceTokenize(corpus)
      .map((s) => basicTokens(s))
      .filter((s) => s.length > 0);
  }

  fit(corpus: string): this {
    const n = this.opts.order;
    const vocab = new Set<string>([EOS]);
    for (const sent of NGramModel.sentences(corpus)) {
      const padded = [...new Array(n - 1).fill(BOS), ...sent, EOS];
      for (const w of sent) vocab.add(w);
      for (let i = n - 1; i < padded.length; i++) {
        const ctx = padded.slice(i - n + 1, i).join(' ');
        const w = padded[i];
        let m = this.counts.get(ctx);
        if (!m) this.counts.set(ctx, (m = new Map()));
        m.set(w, (m.get(w) ?? 0) + 1);
        this.contextTotals.set(ctx, (this.contextTotals.get(ctx) ?? 0) + 1);
        this.unigrams.set(w, (this.unigrams.get(w) ?? 0) + 1);
        this.totalTokens++;
      }
    }
    this.vocab = [...vocab].sort();
    return this;
  }

  get V() {
    return this.vocab.length;
  }

  private alpha(): number {
    return this.opts.smoothing === 'laplace' ? 1 : this.opts.smoothing === 'add-k' ? (this.opts.k ?? 0.5) : 0;
  }

  /** P(w | context). context is the last (n−1) tokens; it is padded with <s> when shorter. */
  prob(w: string, context: string[]): { p: number; count: number; contextCount: number; formula: string } {
    const n = this.opts.order;
    const ctxTokens = [...new Array(Math.max(0, n - 1 - context.length)).fill(BOS), ...context].slice(-(n - 1) || context.length + 1);
    const ctx = n === 1 ? '' : ctxTokens.join(' ');
    const count = this.counts.get(ctx)?.get(w) ?? 0;
    const contextCount = this.contextTotals.get(ctx) ?? 0;
    const a = this.alpha();
    const denom = contextCount + a * this.V;
    const p = denom === 0 ? 0 : (count + a) / denom;
    const cond = n === 1 ? `P(${w})` : `P(${w} | ${ctx})`;
    const formula = a === 0 ? `${cond} = C(${ctx ? ctx + ' ' : ''}${w}) / C(${ctx || '·'}) = ${count} / ${contextCount}` : `${cond} = (${count} + ${a}) / (${contextCount} + ${a}×${this.V})`;
    return { p, count, contextCount, formula };
  }

  nextDistribution(context: string[]): Array<{ word: string; p: number; count: number; formula: string }> {
    return this.vocab
      .map((w) => ({ word: w, ...this.prob(w, context) }))
      .filter((x) => x.p > 0)
      .sort((a, b) => b.p - a.p || (a.word < b.word ? -1 : 1));
  }

  /** Perplexity = exp(−(1/N) Σ log P(w_i | context)), N counts every predicted token incl. </s>. Infinity if any probability is 0. */
  perplexity(corpus: string): { perplexity: number; logProb: number; N: number; zeroProbTokens: string[] } {
    let logProb = 0;
    let N = 0;
    const zero: string[] = [];
    const n = this.opts.order;
    for (const sent of NGramModel.sentences(corpus)) {
      const padded = [...new Array(n - 1).fill(BOS), ...sent, EOS];
      for (let i = n - 1; i < padded.length; i++) {
        const { p } = this.prob(padded[i], padded.slice(i - n + 1, i));
        N++;
        if (p <= 0) zero.push(padded[i]);
        else logProb += Math.log(p);
      }
    }
    if (N === 0) return { perplexity: NaN, logProb: 0, N: 0, zeroProbTokens: [] };
    return { perplexity: zero.length ? Infinity : Math.exp(-logProb / N), logProb, N, zeroProbTokens: zero };
  }

  generate(prompt: string, maxTokens: number, seed: number, strategy: 'sample' | 'greedy' = 'sample'): Trace<{ tokens: string[]; candidates: Array<{ word: string; p: number }>; chosen?: string }> {
    const t = makeTracer<{ tokens: string[]; candidates: Array<{ word: string; p: number }>; chosen?: string }>();
    const rng = createRng(seed);
    const tokens = basicTokens(prompt);
    t.push({ title: 'Prompt', current: { tokens: [...tokens], candidates: [] }, explanation: `Start from ${tokens.length ? `"${tokens.join(' ')}"` : 'an empty context (only <s> padding)'}.`, codeLine: 1 });
    for (let i = 0; i < maxTokens; i++) {
      const ctx = tokens.slice(-(this.opts.order - 1));
      const dist = this.nextDistribution(this.opts.order === 1 ? [] : ctx);
      if (dist.length === 0) {
        t.push({ title: 'Unseen context', current: { tokens: [...tokens], candidates: [] }, explanation: `The context "${ctx.join(' ')}" never appeared in training and there is no smoothing, so every next word has probability 0. This is the sparsity problem of n-gram models.`, codeLine: 3 });
        break;
      }
      const probs = dist.map((d) => d.p);
      const idx = strategy === 'greedy' ? 0 : sampleIndex(probs, rng);
      const chosen = dist[idx].word;
      t.push({
        title: `Step ${i + 1}: “${chosen}”`,
        current: { tokens: [...tokens], candidates: dist.slice(0, 10).map(({ word, p }) => ({ word, p })), chosen },
        operation: `P(w | ${this.opts.order === 1 ? '∅' : ctx.join(' ') || BOS})`,
        decision: `${strategy === 'greedy' ? 'Greedy: highest probability' : 'Sampled'} → "${chosen}" (p = ${dist[idx].p.toFixed(3)})`,
        explanation: `Only the last ${this.opts.order - 1} token(s) are used as context (Markov assumption).`,
        codeLine: 4,
        activeTokens: ctx,
      });
      if (chosen === EOS) break;
      tokens.push(chosen);
    }
    t.push({ title: 'Generated text', current: { tokens: [...tokens], candidates: [] }, explanation: 'Generation stops at </s> or the length limit.', output: tokens.join(' '), codeLine: 6 });
    return t.steps;
  }
}

export interface NGramTableState {
  sentence: string[];
  position: number;
  ngram: string[];
  counts: Array<{ ngram: string; count: number }>;
}

/** Trace that animates the counting of n-grams across the training corpus. */
export function ngramCountTrace(corpus: string, order: number, maxSteps = 40): Trace<NGramTableState> {
  const t = makeTracer<NGramTableState>();
  const counts = new Map<string, number>();
  const sents = NGramModel.sentences(corpus);
  t.push({ title: 'Training corpus', current: { sentence: [], position: -1, ngram: [], counts: [] }, explanation: `${sents.length} sentence(s). Each is padded with ${order - 1} × <s> and a final </s>.`, codeLine: 1 });
  let steps = 0;
  for (const s of sents) {
    const padded = [...new Array(order - 1).fill(BOS), ...s, EOS];
    for (let i = order - 1; i < padded.length; i++) {
      const g = padded.slice(i - order + 1, i + 1);
      const key = g.join(' ');
      counts.set(key, (counts.get(key) ?? 0) + 1);
      if (steps++ < maxSteps)
        t.push({
          title: `Count “${key}”`,
          current: { sentence: padded, position: i, ngram: g, counts: [...counts.entries()].map(([ngram, count]) => ({ ngram, count })).sort((a, b) => b.count - a.count) },
          explanation: `Slide a window of size ${order}: C(${key}) is now ${counts.get(key)}.`,
          codeLine: 3,
          activeTokens: g,
        });
    }
  }
  t.push({
    title: 'Count table complete',
    current: { sentence: [], position: -1, ngram: [], counts: [...counts.entries()].map(([ngram, count]) => ({ ngram, count })).sort((a, b) => b.count - a.count) },
    explanation: `${counts.size} distinct ${order}-grams counted${steps > maxSteps ? ` (animation shows the first ${maxSteps})` : ''}. Divide by context counts to get conditional probabilities (MLE).`,
    codeLine: 5,
  });
  return t.steps;
}
