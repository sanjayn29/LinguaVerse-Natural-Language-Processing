import { makeTracer, type Trace } from '../../types/trace';
import { simpleTokenize } from '../preprocessing';

export const SPECIAL_TOKENS = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]'] as const;

const ABBREVIATIONS = new Set(['mr', 'mrs', 'ms', 'dr', 'prof', 'sr', 'jr', 'st', 'vs', 'etc', 'e.g', 'i.e', 'u.s', 'inc', 'ltd', 'no', 'fig']);

/** Rule-based sentence splitter: splits on . ! ? । (Devanagari danda) followed by whitespace, skipping common abbreviations and decimals. */
export function sentenceTokenize(text: string): string[] {
  const out: string[] = [];
  let start = 0;
  const re = /[.!?।]+["')\]]*(?=\s+|$)/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(text))) {
    const end = m.index + m[0].length;
    const before = text.slice(start, m.index);
    const rawLast = before.match(/([\p{L}.]+)$/u)?.[1] ?? '';
    const lastWord = rawLast.toLowerCase();
    // skip known abbreviations ("Dr.") and single uppercase initials ("J. K. Rowling")
    if (m[0] === '.' && (ABBREVIATIONS.has(lastWord) || /^\p{Lu}$/u.test(rawLast))) continue;
    const s = text.slice(start, end).trim();
    if (s) out.push(s);
    start = end;
  }
  const rest = text.slice(start).trim();
  if (rest) out.push(rest);
  return out;
}

export function wordTokenize(text: string): string[] {
  return simpleTokenize(text);
}

/** User-perceived characters (grapheme clusters). Important for scripts like Tamil where a letter = consonant + vowel sign. */
export function charTokenize(text: string): string[] {
  const Seg = (Intl as unknown as { Segmenter?: new (l?: string, o?: { granularity: string }) => { segment(s: string): Iterable<{ segment: string }> } }).Segmenter;
  if (Seg) return Array.from(new Seg(undefined, { granularity: 'grapheme' }).segment(text), (s) => s.segment).filter((c) => c.trim() !== '');
  return Array.from(text).filter((c) => c.trim() !== '');
}

export function codePoints(text: string): string[] {
  return Array.from(text);
}

export function byteTokenize(text: string): number[] {
  return Array.from(new TextEncoder().encode(text));
}

export interface Vocabulary {
  tokenToId: Map<string, number>;
  idToToken: string[];
}

export function buildVocabulary(tokens: string[], opts: { specials?: boolean; minFreq?: number } = {}): Vocabulary {
  const { specials = true, minFreq = 1 } = opts;
  const freq = new Map<string, number>();
  for (const t of tokens) freq.set(t, (freq.get(t) ?? 0) + 1);
  const idToToken: string[] = specials ? [...SPECIAL_TOKENS] : [];
  // deterministic: sort by frequency desc then alphabetically
  const sorted = [...freq.entries()].filter(([, c]) => c >= minFreq).sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));
  for (const [t] of sorted) if (!idToToken.includes(t)) idToToken.push(t);
  return { idToToken, tokenToId: new Map(idToToken.map((t, i) => [t, i])) };
}

export function encodeWithVocab(tokens: string[], vocab: Vocabulary): number[] {
  const unk = vocab.tokenToId.get('[UNK]') ?? -1;
  return tokens.map((t) => vocab.tokenToId.get(t) ?? unk);
}

/* ------------------------------------------------------------------ */
/* Byte Pair Encoding (Sennrich et al., 2016) — educational trainer   */
/* ------------------------------------------------------------------ */

export const END_OF_WORD = '</w>';

export interface BPEState {
  /** word (as symbol sequence) → frequency */
  words: Array<{ symbols: string[]; freq: number }>;
  vocab: string[];
  merges: Array<[string, string]>;
  pairCounts: Array<{ pair: [string, string]; count: number }>;
  chosen?: [string, string];
}

function countPairs(words: BPEState['words']): Map<string, { pair: [string, string]; count: number }> {
  const counts = new Map<string, { pair: [string, string]; count: number }>();
  for (const w of words)
    for (let i = 0; i < w.symbols.length - 1; i++) {
      const key = w.symbols[i] + '\u0000' + w.symbols[i + 1];
      const e = counts.get(key);
      if (e) e.count += w.freq;
      else counts.set(key, { pair: [w.symbols[i], w.symbols[i + 1]], count: w.freq });
    }
  return counts;
}

function mergeWord(symbols: string[], a: string, b: string): string[] {
  const out: string[] = [];
  for (let i = 0; i < symbols.length; i++) {
    if (i < symbols.length - 1 && symbols[i] === a && symbols[i + 1] === b) {
      out.push(a + b);
      i++;
    } else out.push(symbols[i]);
  }
  return out;
}

function sortedPairs(counts: Map<string, { pair: [string, string]; count: number }>) {
  // ties broken lexicographically for determinism
  return [...counts.values()].sort((x, y) => y.count - x.count || (x.pair.join(' ') < y.pair.join(' ') ? -1 : 1));
}

export function trainBPE(corpus: string, numMerges: number): { trace: Trace<BPEState>; merges: Array<[string, string]>; vocab: string[] } {
  const t = makeTracer<BPEState>();
  const freq = new Map<string, number>();
  for (const w of simpleTokenize(corpus.toLowerCase())) if (/[\p{L}\p{N}]/u.test(w)) freq.set(w, (freq.get(w) ?? 0) + 1);
  let words = [...freq.entries()].map(([w, f]) => ({ symbols: [...charTokenize(w), END_OF_WORD], freq: f }));
  const vocab = [...new Set(words.flatMap((w) => w.symbols))].sort();
  const merges: Array<[string, string]> = [];
  t.push({
    title: 'Character-level vocabulary',
    current: { words: structuredClone(words), vocab: [...vocab], merges: [], pairCounts: [] },
    explanation: `Every word is split into characters plus an end-of-word marker ${END_OF_WORD}. Initial vocabulary size: ${vocab.length}.`,
    codeLine: 1,
    activeComponents: ['vocab'],
    variables: { vocabSize: vocab.length, uniqueWords: words.length },
  });
  for (let k = 0; k < numMerges; k++) {
    const counts = sortedPairs(countPairs(words));
    if (counts.length === 0 || counts[0].count < 1) {
      t.push({ title: 'Stop', current: { words: structuredClone(words), vocab: [...vocab], merges: [...merges], pairCounts: [] }, explanation: 'No more adjacent pairs to merge — every word is a single symbol.', codeLine: 7 });
      break;
    }
    const top = counts.slice(0, 12);
    t.push({
      title: `Merge ${k + 1}: count pairs`,
      current: { words: structuredClone(words), vocab: [...vocab], merges: [...merges], pairCounts: top },
      explanation: `Count every adjacent symbol pair, weighted by word frequency. ${counts.length} distinct pairs found.`,
      codeLine: 3,
      activeComponents: ['pairs'],
      variables: { distinctPairs: counts.length, topPair: top[0].pair.join(' + '), topCount: top[0].count },
    });
    const [a, b] = counts[0].pair;
    t.push({
      title: `Merge ${k + 1}: select “${a}” + “${b}”`,
      current: { words: structuredClone(words), vocab: [...vocab], merges: [...merges], pairCounts: top, chosen: [a, b] },
      decision: `Most frequent pair is (${a}, ${b}) with count ${counts[0].count}${counts[1] && counts[1].count === counts[0].count ? ' (tie broken alphabetically)' : ''}.`,
      explanation: 'BPE greedily merges the most frequent pair.',
      codeLine: 4,
      activeComponents: ['select'],
      activeTokens: [a, b],
    });
    words = words.map((w) => ({ symbols: mergeWord(w.symbols, a, b), freq: w.freq }));
    merges.push([a, b]);
    vocab.push(a + b);
    t.push({
      title: `Merge ${k + 1}: update vocabulary`,
      current: { words: structuredClone(words), vocab: [...vocab], merges: [...merges], pairCounts: [], chosen: [a, b] },
      explanation: `Replace every occurrence of "${a} ${b}" with the new symbol "${a + b}" and add it to the vocabulary (size ${vocab.length}).`,
      codeLine: 5,
      activeComponents: ['merge'],
      activeTokens: [a + b],
      variables: { vocabSize: vocab.length, merges: merges.length },
    });
  }
  t.push({
    title: 'Final subword vocabulary',
    current: { words: structuredClone(words), vocab: [...vocab], merges: [...merges], pairCounts: [] },
    explanation: `Training finished after ${merges.length} merges. The ordered merge list is the tokenizer.`,
    output: merges,
    codeLine: 8,
  });
  return { trace: t.steps, merges, vocab };
}

/** Apply learned merges (in order) to a new word. Unknown characters remain single symbols. */
export function bpeEncodeWord(word: string, merges: Array<[string, string]>): string[] {
  let symbols = [...charTokenize(word.toLowerCase()), END_OF_WORD];
  for (const [a, b] of merges) symbols = mergeWord(symbols, a, b);
  return symbols;
}

export function bpeEncode(text: string, merges: Array<[string, string]>): string[] {
  return simpleTokenize(text.toLowerCase()).flatMap((w) => (/[\p{L}\p{N}]/u.test(w) ? bpeEncodeWord(w, merges) : [w]));
}

/* ------------------------------------------------------------------ */
/* WordPiece — simplified trainer + greedy longest-match encoder      */
/* ------------------------------------------------------------------ */

/**
 * Simplified WordPiece training: like BPE, but the pair score is
 *   score(a,b) = count(ab) / (count(a) · count(b))
 * which prefers merging pairs whose parts rarely appear apart (a likelihood-gain heuristic).
 * Continuation pieces carry the "##" prefix. Simplification: no full language-model likelihood computation.
 */
export function trainWordPiece(corpus: string, numMerges: number): { vocab: string[]; history: Array<{ pair: [string, string]; score: number }> } {
  const freq = new Map<string, number>();
  for (const w of simpleTokenize(corpus.toLowerCase())) if (/[\p{L}\p{N}]/u.test(w)) freq.set(w, (freq.get(w) ?? 0) + 1);
  let words = [...freq.entries()].map(([w, f]) => ({ symbols: charTokenize(w).map((c, i) => (i === 0 ? c : '##' + c)), freq: f }));
  const vocab = new Set(words.flatMap((w) => w.symbols));
  const history: Array<{ pair: [string, string]; score: number }> = [];
  for (let k = 0; k < numMerges; k++) {
    const unit = new Map<string, number>();
    const pairs = new Map<string, { pair: [string, string]; count: number }>();
    for (const w of words) {
      w.symbols.forEach((s) => unit.set(s, (unit.get(s) ?? 0) + w.freq));
      for (let i = 0; i < w.symbols.length - 1; i++) {
        const key = w.symbols[i] + '\u0000' + w.symbols[i + 1];
        const e = pairs.get(key);
        if (e) e.count += w.freq;
        else pairs.set(key, { pair: [w.symbols[i], w.symbols[i + 1]], count: w.freq });
      }
    }
    if (pairs.size === 0) break;
    let best: { pair: [string, string]; score: number } | null = null;
    for (const p of pairs.values()) {
      const score = p.count / ((unit.get(p.pair[0]) ?? 1) * (unit.get(p.pair[1]) ?? 1));
      if (!best || score > best.score + 1e-15 || (Math.abs(score - best.score) < 1e-15 && p.pair.join(' ') < best.pair.join(' '))) best = { pair: p.pair, score };
    }
    if (!best) break;
    const [a, b] = best.pair;
    const merged = a + b.replace(/^##/, '');
    words = words.map((w) => {
      const out: string[] = [];
      for (let i = 0; i < w.symbols.length; i++) {
        if (i < w.symbols.length - 1 && w.symbols[i] === a && w.symbols[i + 1] === b) {
          out.push(merged);
          i++;
        } else out.push(w.symbols[i]);
      }
      return { symbols: out, freq: w.freq };
    });
    vocab.add(merged);
    history.push(best);
  }
  return { vocab: [...vocab], history };
}

/** Greedy longest-match-first WordPiece encoding (as used by BERT). Returns [UNK] if a word cannot be segmented. */
export function wordPieceEncodeWord(word: string, vocab: Set<string>, maxChars = 100): string[] {
  const chars = charTokenize(word.toLowerCase());
  if (chars.length > maxChars) return ['[UNK]'];
  const out: string[] = [];
  let start = 0;
  while (start < chars.length) {
    let end = chars.length;
    let piece: string | null = null;
    while (start < end) {
      const sub = (start > 0 ? '##' : '') + chars.slice(start, end).join('');
      if (vocab.has(sub)) {
        piece = sub;
        break;
      }
      end--;
    }
    if (piece === null) return ['[UNK]'];
    out.push(piece);
    start = end;
  }
  return out;
}

/* ------------------------------------------------------------------ */
/* Unigram LM tokenization — Viterbi segmentation                     */
/* ------------------------------------------------------------------ */

/**
 * Simplified Unigram tokenizer: candidate pieces are all substrings (length ≤ maxLen) with
 * corpus frequency ≥ 2 plus all single characters. Piece probabilities are relative substring
 * frequencies (one estimation pass, no EM pruning — a stated simplification of Kudo, 2018).
 * Segmentation picks the sequence with the highest total log-probability via Viterbi.
 */
export function trainUnigram(corpus: string, maxLen = 6): Map<string, number> {
  const counts = new Map<string, number>();
  const words = simpleTokenize(corpus.toLowerCase()).filter((w) => /[\p{L}\p{N}]/u.test(w));
  for (const w of words) {
    const ch = charTokenize(w);
    for (let i = 0; i < ch.length; i++)
      for (let j = i + 1; j <= Math.min(ch.length, i + maxLen); j++) {
        const s = ch.slice(i, j).join('');
        counts.set(s, (counts.get(s) ?? 0) + 1);
      }
  }
  const kept = [...counts.entries()].filter(([s, c]) => c >= 2 || charTokenize(s).length === 1);
  const total = kept.reduce((a, [, c]) => a + c, 0);
  return new Map(kept.map(([s, c]) => [s, Math.log(c / total)]));
}

export function unigramSegment(word: string, logProbs: Map<string, number>, unkLogProb = -20): { pieces: string[]; logProb: number } {
  const ch = charTokenize(word.toLowerCase());
  const n = ch.length;
  const best = new Array<number>(n + 1).fill(-Infinity);
  const back = new Array<number>(n + 1).fill(-1);
  best[0] = 0;
  for (let end = 1; end <= n; end++)
    for (let start = Math.max(0, end - 12); start < end; start++) {
      const piece = ch.slice(start, end).join('');
      let lp = logProbs.get(piece);
      if (lp === undefined) {
        if (end - start !== 1) continue;
        lp = unkLogProb;
      }
      if (best[start] + lp > best[end]) {
        best[end] = best[start] + lp;
        back[end] = start;
      }
    }
  const pieces: string[] = [];
  let e = n;
  while (e > 0) {
    const s = back[e];
    pieces.unshift(ch.slice(s, e).join(''));
    e = s;
  }
  return { pieces, logProb: best[n] };
}

/** SentencePiece-style pre-processing: whitespace is replaced with the visible meta symbol ▁ so text is treated as a raw stream. */
export function sentencePieceNormalize(text: string): string {
  return '▁' + text.trim().replace(/\s+/g, '▁');
}
