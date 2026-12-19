import { cosine, l2normalize, matvec, norm, dot, type Matrix } from '../../utils/math';
import { basicTokens } from '../preprocessing';
import { sentenceTokenize } from '../tokenization';
import { TfidfVectorizer } from '../vectorization';
import { precisionAtK, recallAtK, reciprocalRank } from '../evaluation';

/* ------------------------------ Chunking ------------------------------ */

export type ChunkStrategy = 'fixed-chars' | 'fixed-words' | 'sentence' | 'paragraph';

export interface Chunk {
  id: string;
  docId: string;
  text: string;
  start: number; // character offset in source
  end: number;
  size: number; // measured in `unit`
  unit: 'characters' | 'words' | 'sentences' | 'paragraphs';
  overlapStart: number; // characters at the start shared with the previous chunk
}

export interface ChunkOptions {
  strategy: ChunkStrategy;
  size: number;
  overlap: number;
}

export function chunkText(text: string, docId: string, opts: ChunkOptions): Chunk[] {
  const { strategy } = opts;
  const size = Math.max(1, Math.floor(opts.size));
  const overlap = Math.max(0, Math.min(Math.floor(opts.overlap), size - 1));
  if (!text.trim()) return [];
  const chunks: Chunk[] = [];
  const make = (start: number, end: number, sz: number, unit: Chunk['unit']) => {
    const prevEnd = chunks.at(-1)?.end ?? start;
    chunks.push({ id: `${docId}#${chunks.length + 1}`, docId, text: text.slice(start, end), start, end, size: sz, unit, overlapStart: Math.max(0, prevEnd - start) });
  };
  if (strategy === 'fixed-chars') {
    const step = size - overlap;
    for (let s = 0; s < text.length; s += step) {
      const e = Math.min(text.length, s + size);
      make(s, e, e - s, 'characters');
      if (e >= text.length) break;
    }
    return chunks;
  }
  // unit spans with character offsets
  let spans: Array<[number, number]> = [];
  let unit: Chunk['unit'] = 'words';
  if (strategy === 'fixed-words') {
    for (const m of text.matchAll(/\S+/g)) spans.push([m.index!, m.index! + m[0].length]);
  } else if (strategy === 'sentence') {
    unit = 'sentences';
    let from = 0;
    for (const s of sentenceTokenize(text)) {
      const i = text.indexOf(s, from);
      spans.push([i, i + s.length]);
      from = i + s.length;
    }
  } else {
    unit = 'paragraphs';
    for (const m of text.matchAll(/[^\n]+(?:\n(?!\s*\n)[^\n]+)*/g)) if (m[0].trim()) spans.push([m.index!, m.index! + m[0].length]);
  }
  spans = spans.filter(([a, b]) => b > a);
  const step = size - overlap;
  for (let s = 0; s < spans.length; s += step) {
    const group = spans.slice(s, s + size);
    make(group[0][0], group[group.length - 1][1], group.length, unit);
    if (s + size >= spans.length) break;
  }
  return chunks;
}

/* ------------------------------- BM25 ------------------------------- */

export class BM25 {
  docs: string[][] = [];
  df = new Map<string, number>();
  avgdl = 0;
  constructor(public k1 = 1.5, public b = 0.75) {}
  fit(texts: string[]): this {
    this.docs = texts.map((t) => basicTokens(t, true));
    this.df.clear();
    for (const d of this.docs) for (const w of new Set(d)) this.df.set(w, (this.df.get(w) ?? 0) + 1);
    this.avgdl = this.docs.reduce((s, d) => s + d.length, 0) / Math.max(1, this.docs.length);
    return this;
  }
  /** Okapi BM25 IDF with +1 inside the log (Lucene variant) so it is never negative. */
  idf(term: string): number {
    const N = this.docs.length;
    const df = this.df.get(term) ?? 0;
    return Math.log(1 + (N - df + 0.5) / (df + 0.5));
  }
  scoreDoc(query: string, i: number): { score: number; terms: Array<{ term: string; tf: number; idf: number; contribution: number }> } {
    const d = this.docs[i];
    const terms = [...new Set(basicTokens(query, true))].map((term) => {
      const tf = d.filter((w) => w === term).length;
      const idf = this.idf(term);
      const denom = tf + this.k1 * (1 - this.b + (this.b * d.length) / (this.avgdl || 1));
      return { term, tf, idf, contribution: denom === 0 ? 0 : (idf * tf * (this.k1 + 1)) / denom };
    });
    return { score: terms.reduce((s, t) => s + t.contribution, 0), terms };
  }
  scores(query: string): number[] {
    return this.docs.map((_, i) => this.scoreDoc(query, i).score);
  }
}

/* ------------------------- LSA dense embeddings ------------------------- */

/**
 * Latent Semantic Analysis: truncated SVD of the TF-IDF document-term matrix, computed with
 * power iteration on XᵀX. Produces DENSE k-dimensional vectors where documents sharing related
 * (co-occurring) vocabulary are close even without exact word overlap.
 */
export class LSAEmbedder {
  tfidf = new TfidfVectorizer({ removeStopWords: true, norm: 'l2' });
  components: Matrix = []; // k × V
  singular: number[] = [];
  constructor(public k = 8) {}
  fit(texts: string[]): this {
    this.tfidf.fit(texts);
    const X = this.tfidf.transform(texts);
    const V = this.tfidf.vocabulary.length;
    if (V === 0) return this;
    const kk = Math.min(this.k, V, texts.length);
    // C = XᵀX (V×V) applied implicitly
    const applyC = (v: number[]) => {
      const Xv = X.map((row) => dot(row, v));
      const out = new Array(V).fill(0);
      X.forEach((row, i) => {
        if (Xv[i] !== 0) for (let j = 0; j < V; j++) out[j] += row[j] * Xv[i];
      });
      return out;
    };
    this.components = [];
    this.singular = [];
    for (let c = 0; c < kk; c++) {
      let v = l2normalize(Array.from({ length: V }, (_, i) => Math.sin(i * 7.13 + c * 3.7) + 1.1));
      let lambda = 0;
      for (let it = 0; it < 100; it++) {
        let w = applyC(v);
        for (const p of this.components) {
          const proj = dot(w, p);
          w = w.map((x, j) => x - proj * p[j]);
        }
        const n = norm(w);
        if (n < 1e-12) break;
        v = w.map((x) => x / n);
        lambda = n;
      }
      if (lambda < 1e-10) break;
      this.components.push(v);
      this.singular.push(Math.sqrt(lambda));
    }
    return this;
  }
  embed(text: string): number[] {
    const x = this.tfidf.transformOne(text);
    return this.components.length ? matvec(this.components, x) : [];
  }
}

/* ------------------------------ Search ------------------------------ */

export type RetrievalMethod = 'keyword' | 'bm25' | 'tfidf' | 'dense' | 'hybrid';

export const RETRIEVAL_INFO: Record<RetrievalMethod, string> = {
  keyword: 'Keyword overlap — counts how many distinct query words (stop words removed) appear in the chunk.',
  bm25: 'BM25 (k1 = 1.5, b = 0.75) — sparse lexical ranking with term-frequency saturation and length normalization.',
  tfidf: 'TF-IDF cosine — sparse vectors, cosine similarity.',
  dense: 'Dense (LSA) — truncated SVD of TF-IDF; cosine similarity in a latent space. Replace with a neural embedding model for true semantic search.',
  hybrid: 'Hybrid — 0.5·BM25 + 0.5·dense, each min-max normalized to [0, 1] over the collection.',
};

export interface SearchHit {
  index: number;
  id: string;
  score: number;
}

export interface Retriever {
  ids: string[];
  texts: string[];
  bm25: BM25;
  tfidf: TfidfVectorizer;
  tfidfDocs: number[][];
  lsa: LSAEmbedder;
  denseDocs: number[][];
  externalDense?: { docs: number[][]; embed: (q: string) => Promise<number[]>; name: string };
}

export function buildRetriever(ids: string[], texts: string[], lsaDims = 8): Retriever {
  const bm25 = new BM25().fit(texts);
  const tfidf = new TfidfVectorizer({ removeStopWords: true }).fit(texts);
  const lsa = new LSAEmbedder(lsaDims).fit(texts);
  return { ids, texts, bm25, tfidf, tfidfDocs: tfidf.transform(texts), lsa, denseDocs: texts.map((t) => lsa.embed(t)) };
}

function minmax(v: number[]): number[] {
  const lo = Math.min(...v);
  const hi = Math.max(...v);
  return v.map((x) => (hi - lo < 1e-12 ? (hi > 0 ? 1 : 0) : (x - lo) / (hi - lo)));
}

export function scoreAll(r: Retriever, query: string, method: RetrievalMethod, queryDense?: number[]): number[] {
  if (r.texts.length === 0) return [];
  switch (method) {
    case 'keyword': {
      const q = new Set(basicTokens(query, true));
      return r.texts.map((t) => {
        const d = new Set(basicTokens(t, true));
        let c = 0;
        for (const w of q) if (d.has(w)) c++;
        return c;
      });
    }
    case 'bm25': return r.bm25.scores(query);
    case 'tfidf': {
      const q = r.tfidf.transformOne(query);
      return r.tfidfDocs.map((d) => cosine(q, d));
    }
    case 'dense': {
      if (queryDense && r.externalDense) return r.externalDense.docs.map((d) => cosine(queryDense, d));
      const q = r.lsa.embed(query);
      return r.denseDocs.map((d) => (q.length ? cosine(q, d) : 0));
    }
    case 'hybrid': {
      const a = minmax(scoreAll(r, query, 'bm25'));
      const b = minmax(scoreAll(r, query, 'dense', queryDense));
      return a.map((x, i) => 0.5 * x + 0.5 * b[i]);
    }
  }
}

export function search(r: Retriever, query: string, method: RetrievalMethod, k: number, threshold = 0, queryDense?: number[]): SearchHit[] {
  const s = scoreAll(r, query, method, queryDense);
  return s
    .map((score, index) => ({ index, id: r.ids[index], score }))
    .filter((h) => h.score > threshold)
    .sort((a, b) => b.score - a.score || a.index - b.index)
    .slice(0, k);
}

export function evaluateRetrieval(r: Retriever, evalSet: Array<{ query: string; relevant: string[] }>, method: RetrievalMethod, k: number) {
  const per = evalSet.map((q) => {
    const ranked = search(r, q.query, method, r.texts.length).map((h) => h.id);
    const rel = new Set(q.relevant);
    return { query: q.query, ranked: ranked.slice(0, k), precision: precisionAtK(ranked, rel, k), recall: recallAtK(ranked, rel, k), rr: reciprocalRank(ranked, rel) };
  });
  const avg = (f: (x: (typeof per)[number]) => number) => (per.length ? per.reduce((s, x) => s + f(x), 0) / per.length : 0);
  return { per, precisionAtK: avg((x) => x.precision), recallAtK: avg((x) => x.recall), mrr: avg((x) => x.rr) };
}

/* ------------------------ Extractive grounded answer ------------------------ */

export interface ExtractiveAnswer {
  sentence: string;
  chunkId: string;
  overlap: string[];
  score: number;
}

/**
 * Retrieval-only "answer": returns the sentence from the retrieved chunks with the highest
 * query-word overlap (stop words removed), together with its source chunk id as citation.
 * Returns null if no sentence shares any content word with the query — the system then says it cannot answer.
 */
export function extractiveAnswer(query: string, chunks: Array<{ id: string; text: string }>): ExtractiveAnswer | null {
  const q = new Set(basicTokens(query, true));
  let best: ExtractiveAnswer | null = null;
  for (const c of chunks)
    for (const s of sentenceTokenize(c.text)) {
      const toks = new Set(basicTokens(s, true));
      const overlap = [...q].filter((w) => toks.has(w));
      const score = overlap.length / Math.sqrt(Math.max(1, toks.size));
      if (overlap.length > 0 && (!best || score > best.score)) best = { sentence: s, chunkId: c.id, overlap, score };
    }
  return best;
}
