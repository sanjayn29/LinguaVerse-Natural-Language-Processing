import { makeTracer, type Trace } from '../../types/trace';
import { cosine, dot, norm } from '../../utils/math';
import { basicTokens } from '../preprocessing';

export function ngrams(tokens: string[], n: number): string[] {
  if (n < 1) throw new Error('n must be ≥ 1');
  const out: string[] = [];
  for (let i = 0; i + n <= tokens.length; i++) out.push(tokens.slice(i, i + n).join(' '));
  return out;
}

export function ngramRange(tokens: string[], min: number, max: number): string[] {
  const out: string[] = [];
  for (let n = min; n <= max; n++) out.push(...ngrams(tokens, n));
  return out;
}

export interface VectorizerOptions {
  ngramMin?: number;
  ngramMax?: number;
  removeStopWords?: boolean;
  binary?: boolean;
  minDf?: number;
  maxFeatures?: number;
}

export type TfMethod = 'raw' | 'binary' | 'log' | 'frequency';
export type IdfMethod = 'smooth' | 'standard' | 'none';
export type NormMethod = 'l2' | 'l1' | 'none';

export interface TfidfOptions extends VectorizerOptions {
  tf?: TfMethod;
  idf?: IdfMethod;
  norm?: NormMethod;
}

/** Feature extractor that is fit on training documents only and then applied to any document (prevents leakage). */
export class CountVectorizer {
  vocabulary: string[] = [];
  index = new Map<string, number>();
  documentFrequency: number[] = [];
  nDocs = 0;
  constructor(public opts: VectorizerOptions = {}) {}

  analyze(doc: string): string[] {
    const toks = basicTokens(doc, this.opts.removeStopWords ?? false);
    return ngramRange(toks, this.opts.ngramMin ?? 1, this.opts.ngramMax ?? 1);
  }

  fit(docs: string[]): this {
    const df = new Map<string, number>();
    const tf = new Map<string, number>();
    for (const d of docs) {
      const terms = this.analyze(d);
      for (const t of terms) tf.set(t, (tf.get(t) ?? 0) + 1);
      for (const t of new Set(terms)) df.set(t, (df.get(t) ?? 0) + 1);
    }
    let vocab = [...df.keys()].filter((t) => (df.get(t) ?? 0) >= (this.opts.minDf ?? 1));
    if (this.opts.maxFeatures && vocab.length > this.opts.maxFeatures) {
      vocab = vocab.sort((a, b) => (tf.get(b) ?? 0) - (tf.get(a) ?? 0) || (a < b ? -1 : 1)).slice(0, this.opts.maxFeatures);
    }
    vocab.sort();
    this.vocabulary = vocab;
    this.index = new Map(vocab.map((t, i) => [t, i]));
    this.documentFrequency = vocab.map((t) => df.get(t) ?? 0);
    this.nDocs = docs.length;
    return this;
  }

  transformOne(doc: string): number[] {
    const v = new Array(this.vocabulary.length).fill(0);
    for (const t of this.analyze(doc)) {
      const i = this.index.get(t);
      if (i !== undefined) v[i] = this.opts.binary ? 1 : v[i] + 1;
    }
    return v;
  }

  transform(docs: string[]): number[][] {
    return docs.map((d) => this.transformOne(d));
  }
}

export function computeIdf(df: number, n: number, method: IdfMethod): number {
  if (method === 'none') return 1;
  if (method === 'smooth') return Math.log((1 + n) / (1 + df)) + 1; // scikit-learn smooth_idf=True
  if (df === 0) return 0; // undefined; term never seen
  return Math.log(n / df) + 1; // scikit-learn smooth_idf=False
}

export function computeTf(count: number, docLength: number, method: TfMethod): number {
  switch (method) {
    case 'raw': return count;
    case 'binary': return count > 0 ? 1 : 0;
    case 'log': return count > 0 ? 1 + Math.log(count) : 0;
    case 'frequency': return docLength > 0 ? count / docLength : 0;
  }
}

export function normalizeVector(v: number[], method: NormMethod): number[] {
  if (method === 'none') return v;
  const n = method === 'l2' ? norm(v) : v.reduce((s, x) => s + Math.abs(x), 0);
  return n === 0 ? v.slice() : v.map((x) => x / n);
}

export class TfidfVectorizer {
  counter: CountVectorizer;
  idf: number[] = [];
  constructor(public opts: TfidfOptions = {}) {
    this.counter = new CountVectorizer({ ...opts, binary: false });
  }
  get vocabulary() {
    return this.counter.vocabulary;
  }
  fit(docs: string[]): this {
    this.counter.fit(docs);
    this.idf = this.counter.documentFrequency.map((df) => computeIdf(df, this.counter.nDocs, this.opts.idf ?? 'smooth'));
    return this;
  }
  transformOne(doc: string): number[] {
    const counts = this.counter.transformOne(doc);
    const len = counts.reduce((a, b) => a + b, 0);
    const v = counts.map((c, i) => computeTf(c, len, this.opts.tf ?? 'raw') * this.idf[i]);
    return normalizeVector(v, this.opts.norm ?? 'l2');
  }
  transform(docs: string[]): number[][] {
    return docs.map((d) => this.transformOne(d));
  }
}

export interface TfidfCell {
  term: string;
  doc: number;
  count: number;
  docLength: number;
  tf: number;
  df: number;
  idf: number;
  raw: number;
  normalized: number;
}

export interface TfidfReport {
  vocabulary: string[];
  counts: number[][];
  df: number[];
  idf: number[];
  tf: number[][];
  raw: number[][];
  weights: number[][];
  nDocs: number;
}

export function tfidfReport(docs: string[], opts: TfidfOptions = {}): TfidfReport {
  const v = new TfidfVectorizer(opts).fit(docs);
  const counts = v.counter.transform(docs);
  const tf = counts.map((row) => {
    const len = row.reduce((a, b) => a + b, 0);
    return row.map((c) => computeTf(c, len, opts.tf ?? 'raw'));
  });
  const raw = tf.map((row) => row.map((x, i) => x * v.idf[i]));
  const weights = raw.map((r) => normalizeVector(r, opts.norm ?? 'l2'));
  return { vocabulary: v.vocabulary, counts, df: v.counter.documentFrequency, idf: v.idf, tf, raw, weights, nDocs: docs.length };
}

export interface BowState {
  docs: string[];
  tokens: string[][];
  vocabulary: string[];
  matrix: number[][];
  activeDoc?: number;
  activeTerm?: string;
}

export function bowTrace(docs: string[], opts: VectorizerOptions = {}): Trace<BowState> {
  const t = makeTracer<BowState>();
  const cv = new CountVectorizer(opts);
  const tokens = docs.map((d) => cv.analyze(d));
  t.push({ title: 'Document collection', current: { docs, tokens: [], vocabulary: [], matrix: [] }, explanation: `${docs.length} documents are the input.`, codeLine: 1, activeComponents: ['docs'] });
  t.push({ title: 'Tokenize each document', current: { docs, tokens, vocabulary: [], matrix: [] }, explanation: 'Each document is lowercased, stripped of punctuation and split into terms (n-grams if configured).', codeLine: 2, activeComponents: ['tokens'] });
  cv.fit(docs);
  t.push({
    title: 'Build vocabulary',
    current: { docs, tokens, vocabulary: cv.vocabulary, matrix: [] },
    explanation: `The vocabulary is the sorted set of unique terms across all documents: |V| = ${cv.vocabulary.length}.`,
    codeLine: 3,
    activeComponents: ['vocab'],
    variables: { vocabularySize: cv.vocabulary.length },
  });
  const matrix: number[][] = docs.map(() => new Array(cv.vocabulary.length).fill(0));
  docs.forEach((d, di) => {
    const row = cv.transformOne(d);
    matrix[di] = row;
    t.push({
      title: `Count terms in doc ${di + 1}`,
      current: { docs, tokens, vocabulary: cv.vocabulary, matrix: matrix.map((r) => r.slice()), activeDoc: di },
      explanation: `Row ${di + 1} of the document-term matrix: each cell counts how often that vocabulary term appears in document ${di + 1}. Word order is discarded.`,
      codeLine: 5,
      activeComponents: ['matrix'],
      variables: { nonZero: row.filter((x) => x > 0).length, sparsity: row.length ? 1 - row.filter((x) => x > 0).length / row.length : 0 },
    });
  });
  const nz = matrix.flat().filter((x) => x > 0).length;
  const total = matrix.length * cv.vocabulary.length;
  t.push({
    title: 'Document-term matrix',
    current: { docs, tokens, vocabulary: cv.vocabulary, matrix },
    explanation: `Final ${docs.length} × ${cv.vocabulary.length} matrix. ${total ? ((1 - nz / total) * 100).toFixed(1) : 0}% of the cells are zero — this is why real systems store BoW vectors sparsely.`,
    output: matrix,
    codeLine: 6,
    metrics: { sparsity: total ? 1 - nz / total : 0 },
  });
  return t.steps;
}

export interface CosineBreakdown {
  vocabulary: string[];
  a: number[];
  b: number[];
  dot: number;
  normA: number;
  normB: number;
  similarity: number;
  zeroVector: boolean;
}

export function cosineBreakdown(docA: string, docB: string, mode: 'count' | 'tfidf' = 'count'): CosineBreakdown {
  let vocab: string[];
  let a: number[];
  let b: number[];
  if (mode === 'tfidf') {
    const v = new TfidfVectorizer({ norm: 'none' }).fit([docA, docB]);
    vocab = v.vocabulary;
    [a, b] = v.transform([docA, docB]);
  } else {
    const cv = new CountVectorizer().fit([docA, docB]);
    vocab = cv.vocabulary;
    [a, b] = cv.transform([docA, docB]);
  }
  const d = vocab.length ? dot(a, b) : 0;
  const na = vocab.length ? norm(a) : 0;
  const nb = vocab.length ? norm(b) : 0;
  return { vocabulary: vocab, a, b, dot: d, normA: na, normB: nb, similarity: vocab.length ? cosine(a, b) : 0, zeroVector: na === 0 || nb === 0 };
}

export function oneHot(tokens: string[]): { vocabulary: string[]; vectors: number[][] } {
  const vocabulary = [...new Set(tokens)].sort();
  const idx = new Map(vocabulary.map((t, i) => [t, i]));
  return { vocabulary, vectors: tokens.map((t) => vocabulary.map((_, i) => (i === idx.get(t) ? 1 : 0))) };
}
