import { cosine } from '../../utils/math';
import { createRng } from '../../utils/random';
import { basicTokens, STOP_WORDS } from '../preprocessing';
import { sentenceTokenize } from '../tokenization';
import { TfidfVectorizer } from '../vectorization';

/* ------------------------------ TextRank ------------------------------ */

export interface RankedSentence {
  index: number;
  sentence: string;
  score: number;
  selected: boolean;
}

export interface TextRankResult {
  sentences: RankedSentence[];
  similarity: number[][];
  iterations: number;
  history: number[][];
}

/**
 * TextRank (Mihalcea & Tarau, 2004) for extractive summarization: sentences are graph nodes,
 * edges are TF-IDF cosine similarities, scores are computed with weighted PageRank (d = 0.85).
 */
export function textRank(text: string, numSentences: number, damping = 0.85, maxIter = 100, tol = 1e-6): TextRankResult {
  const sents = sentenceTokenize(text);
  const n = sents.length;
  if (n === 0) return { sentences: [], similarity: [], iterations: 0, history: [] };
  const vec = new TfidfVectorizer({ removeStopWords: true }).fit(sents);
  const X = vec.transform(sents);
  const sim = X.map((a, i) => X.map((b, j) => (i === j ? 0 : cosine(a, b))));
  const outSum = sim.map((row) => row.reduce((s, x) => s + x, 0));
  let scores = new Array(n).fill(1 / n);
  const history = [scores.slice()];
  let it = 0;
  for (; it < maxIter; it++) {
    const next = scores.map((_, i) => (1 - damping) / n + damping * sim.reduce((s, row, j) => s + (outSum[j] > 0 ? (row[i] / outSum[j]) * scores[j] : scores[j] / n), 0));
    const delta = next.reduce((s, x, i) => s + Math.abs(x - scores[i]), 0);
    scores = next;
    history.push(scores.slice());
    if (delta < tol) break;
  }
  const k = Math.max(1, Math.min(numSentences, n));
  const top = new Set(scores.map((s, i) => [s, i] as const).sort((a, b) => b[0] - a[0] || a[1] - b[1]).slice(0, k).map(([, i]) => i));
  return { sentences: sents.map((s, i) => ({ index: i, sentence: s, score: scores[i], selected: top.has(i) })), similarity: sim, iterations: it + 1, history };
}

/** Frequency-based summarization (Luhn-style): sentence score = Σ normalized content-word frequency / length. */
export function frequencySummary(text: string, numSentences: number): RankedSentence[] {
  const sents = sentenceTokenize(text);
  const freq = new Map<string, number>();
  for (const s of sents) for (const w of basicTokens(s, true)) freq.set(w, (freq.get(w) ?? 0) + 1);
  const maxF = Math.max(1, ...freq.values());
  const scores = sents.map((s) => {
    const toks = basicTokens(s, true);
    return toks.length ? toks.reduce((a, w) => a + (freq.get(w) ?? 0) / maxF, 0) / toks.length : 0;
  });
  const k = Math.max(1, Math.min(numSentences, sents.length));
  const top = new Set(scores.map((s, i) => [s, i] as const).sort((a, b) => b[0] - a[0] || a[1] - b[1]).slice(0, k).map(([, i]) => i));
  return sents.map((s, i) => ({ index: i, sentence: s, score: scores[i], selected: top.has(i) }));
}

/* ------------------------------ RAKE ------------------------------ */

/** RAKE (Rose et al., 2010): candidate phrases split at stop words/punctuation; word score = degree / frequency. */
export function rake(text: string, top = 10): Array<{ phrase: string; score: number }> {
  const phrases: string[][] = [];
  for (const piece of text.toLowerCase().split(/[.,;:!?()"\n\u2013\u2014-]+/)) {
    let cur: string[] = [];
    for (const w of piece.split(/\s+/).map((x) => x.replace(/[^\p{L}\p{N}']/gu, '')).filter(Boolean)) {
      if (STOP_WORDS.has(w)) {
        if (cur.length) phrases.push(cur);
        cur = [];
      } else cur.push(w);
    }
    if (cur.length) phrases.push(cur);
  }
  const freq = new Map<string, number>();
  const degree = new Map<string, number>();
  for (const p of phrases)
    for (const w of p) {
      freq.set(w, (freq.get(w) ?? 0) + 1);
      degree.set(w, (degree.get(w) ?? 0) + p.length);
    }
  const seen = new Map<string, number>();
  for (const p of phrases) seen.set(p.join(' '), p.reduce((s, w) => s + (degree.get(w) ?? 0) / (freq.get(w) ?? 1), 0));
  return [...seen.entries()].map(([phrase, score]) => ({ phrase, score })).sort((a, b) => b.score - a.score || (a.phrase < b.phrase ? -1 : 1)).slice(0, top);
}

/* ---------------------- K-means topic discovery ---------------------- */

export interface TopicResult {
  assignments: number[];
  topics: Array<{ id: number; keywords: Array<{ term: string; weight: number }>; size: number }>;
  distances: number[][]; // doc × topic cosine similarity
  iterations: number;
}

/** Spherical k-means on L2-normalized TF-IDF vectors with seeded k-means++ initialization. Topic keywords = top centroid terms. */
export function kmeansTopics(docs: string[], k: number, seed: number, maxIter = 50): TopicResult {
  const vec = new TfidfVectorizer({ removeStopWords: true }).fit(docs);
  const X = vec.transform(docs);
  const n = X.length;
  const kk = Math.max(1, Math.min(k, n));
  if (n === 0 || vec.vocabulary.length === 0) return { assignments: [], topics: [], distances: [], iterations: 0 };
  const rng = createRng(seed);
  const centroids: number[][] = [X[Math.floor(rng() * n)].slice()];
  while (centroids.length < kk) {
    const d2 = X.map((x) => Math.min(...centroids.map((c) => 1 - cosine(x, c))) ** 2);
    const total = d2.reduce((a, b) => a + b, 0);
    let r = rng() * total;
    let idx = 0;
    for (; idx < n - 1; idx++) {
      r -= d2[idx];
      if (r <= 0) break;
    }
    centroids.push(X[idx].slice());
  }
  let assignments = new Array(n).fill(-1);
  let it = 0;
  for (; it < maxIter; it++) {
    const next = X.map((x) => {
      let best = 0;
      let bs = -Infinity;
      centroids.forEach((c, j) => {
        const s = cosine(x, c);
        if (s > bs) {
          bs = s;
          best = j;
        }
      });
      return best;
    });
    const changed = next.some((a, i) => a !== assignments[i]);
    assignments = next;
    for (let j = 0; j < kk; j++) {
      const members = X.filter((_, i) => assignments[i] === j);
      if (members.length) centroids[j] = members[0].map((_, d) => members.reduce((s, m) => s + m[d], 0) / members.length);
    }
    if (!changed) break;
  }
  const topics = centroids.map((c, j) => ({
    id: j,
    keywords: c.map((w, i) => ({ term: vec.vocabulary[i], weight: w })).sort((a, b) => b.weight - a.weight).slice(0, 5).filter((x) => x.weight > 0),
    size: assignments.filter((a) => a === j).length,
  }));
  return { assignments, topics, distances: X.map((x) => centroids.map((c) => cosine(x, c))), iterations: it + 1 };
}

/* -------------------- Extractive QA (lexical baseline) -------------------- */

export interface QASpan {
  sentence: string;
  sentenceIndex: number;
  score: number;
  matched: string[];
}

/**
 * Lexical baseline for extractive QA: ranks context sentences by overlap with question content words
 * (weighted by inverse sentence frequency). It returns the best SENTENCE, not a precise span — a trained
 * QA model is needed for exact answer spans.
 */
export function lexicalQA(context: string, question: string): QASpan[] {
  const sents = sentenceTokenize(context);
  const q = [...new Set(basicTokens(question, true))];
  const sf = new Map<string, number>();
  const tokenSets = sents.map((s) => new Set(basicTokens(s, true)));
  for (const ts of tokenSets) for (const w of ts) sf.set(w, (sf.get(w) ?? 0) + 1);
  return sents
    .map((s, i) => {
      const matched = q.filter((w) => tokenSets[i].has(w));
      const score = matched.reduce((a, w) => a + Math.log(1 + sents.length / (sf.get(w) ?? 1)), 0);
      return { sentence: s, sentenceIndex: i, score, matched };
    })
    .sort((a, b) => b.score - a.score || a.sentenceIndex - b.sentenceIndex);
}

/* --------------------------- Context window --------------------------- */

export interface ContextSegment {
  id: 'system' | 'history' | 'retrieved' | 'user' | 'output';
  label: string;
  tokens: number;
}

export type TruncationStrategy = 'drop-oldest-history' | 'drop-retrieved' | 'truncate-user';

/** Allocates a fixed token budget. Order of sacrifice depends on the strategy; system prompt and reserved output are never dropped. */
export function fitContext(segments: ContextSegment[], capacity: number, strategy: TruncationStrategy) {
  const out = segments.map((s) => ({ ...s, kept: s.tokens, dropped: 0 }));
  const used = () => out.reduce((s, x) => s + x.kept, 0);
  const order: ContextSegment['id'][] = strategy === 'drop-oldest-history' ? ['history', 'retrieved', 'user'] : strategy === 'drop-retrieved' ? ['retrieved', 'history', 'user'] : ['user', 'history', 'retrieved'];
  for (const id of order) {
    const over = used() - capacity;
    if (over <= 0) break;
    const seg = out.find((s) => s.id === id);
    if (!seg) continue;
    const cut = Math.min(seg.kept, over);
    seg.kept -= cut;
    seg.dropped += cut;
  }
  const total = used();
  return { segments: out, used: total, remaining: Math.max(0, capacity - total), overflow: Math.max(0, total - capacity) };
}

/** Rough token estimate used by the simulator: ≈ 4 characters per token for English (stated heuristic, not a real tokenizer). */
export function estimateTokens(text: string): number {
  return Math.ceil(text.length / 4);
}
