import { describe, expect, it } from 'vitest';
import { BM25, buildRetriever, chunkText, evaluateRetrieval, extractiveAnswer, search } from './index';
import { fitContext, frequencySummary, kmeansTopics, lexicalQA, rake, textRank } from '../applications';
import { KNOWLEDGE_BASE, RETRIEVAL_EVAL, SUMMARIZATION_TEXT, TOPIC_DOCS, QA_EXAMPLES } from '../../datasets';

describe('chunking', () => {
  it('fixed character chunks with overlap', () => {
    const c = chunkText('abcdefghij', 'd', { strategy: 'fixed-chars', size: 4, overlap: 2 });
    expect(c.map((x) => x.text)).toEqual(['abcd', 'cdef', 'efgh', 'ghij']);
    expect(c[1].overlapStart).toBe(2);
    expect(c[0].unit).toBe('characters');
  });
  it('word chunks preserve source offsets', () => {
    const text = 'one two three four five';
    const c = chunkText(text, 'd', { strategy: 'fixed-words', size: 2, overlap: 1 });
    expect(c.map((x) => x.text)).toEqual(['one two', 'two three', 'three four', 'four five']);
    c.forEach((x) => expect(text.slice(x.start, x.end)).toBe(x.text));
  });
  it('sentence chunks', () => {
    const c = chunkText('A b. C d. E f.', 'd', { strategy: 'sentence', size: 2, overlap: 0 });
    expect(c.map((x) => x.text)).toEqual(['A b. C d.', 'E f.']);
  });
  it('clamps overlap ≥ size and handles empty text', () => {
    expect(chunkText('abcdef', 'd', { strategy: 'fixed-chars', size: 3, overlap: 10 }).length).toBe(4);
    expect(chunkText('   ', 'd', { strategy: 'fixed-chars', size: 3, overlap: 0 })).toEqual([]);
  });
});

describe('BM25', () => {
  it('scores matching docs higher and uses non-negative idf', () => {
    const b = new BM25().fit(['the cat sat on the mat', 'dogs chase cats', 'quantum physics lecture']);
    const s = b.scores('cat mat');
    expect(s[0]).toBeGreaterThan(s[1]);
    expect(s[2]).toBe(0);
    expect(b.idf('cat')).toBeGreaterThan(0);
  });
  it('known value for a single-term query', () => {
    const b = new BM25(1.2, 0.75).fit(['apple banana', 'cherry']);
    // N=2, df(apple)=1 → idf = ln(1 + 1.5/1.5) = ln 2; tf=1, |d|=2, avgdl=1.5
    const expected = (Math.log(2) * 1 * 2.2) / (1 + 1.2 * (1 - 0.75 + (0.75 * 2) / 1.5));
    expect(b.scoreDoc('apple', 0).score).toBeCloseTo(expected, 10);
  });
});

describe('retrieval', () => {
  const r = buildRetriever(KNOWLEDGE_BASE.map((d) => d.id), KNOWLEDGE_BASE.map((d) => d.text));
  it.each(['keyword', 'bm25', 'tfidf', 'dense', 'hybrid'] as const)('%s returns ranked hits', (m) => {
    const hits = search(r, 'attention queries keys values', m, 3);
    expect(hits.length).toBeGreaterThan(0);
    for (let i = 1; i < hits.length; i++) expect(hits[i - 1].score).toBeGreaterThanOrEqual(hits[i].score);
  });
  it('BM25 finds the attention document first', () => expect(search(r, 'queries keys values softmax', 'bm25', 1)[0].id).toBe('attention'));
  it('empty retrieval results for a nonsense query', () => expect(search(r, 'zzzz qqqq', 'bm25', 3)).toEqual([]));
  it('evaluation metrics are in [0,1]', () => {
    const e = evaluateRetrieval(r, RETRIEVAL_EVAL, 'bm25', 3);
    for (const v of [e.precisionAtK, e.recallAtK, e.mrr]) expect(v >= 0 && v <= 1).toBe(true);
    expect(e.mrr).toBeGreaterThan(0.5);
  });
  it('extractive answer cites a chunk or returns null', () => {
    const a = extractiveAnswer('What does BM25 use?', [{ id: 'c1', text: KNOWLEDGE_BASE.find((d) => d.id === 'bm25')!.text }]);
    expect(a?.chunkId).toBe('c1');
    expect(extractiveAnswer('pizza toppings', [{ id: 'c1', text: 'Attention uses queries.' }])).toBeNull();
  });
});

describe('applications', () => {
  it('TextRank scores sum to ~1 and selects k sentences', () => {
    const r = textRank(SUMMARIZATION_TEXT, 3);
    expect(r.sentences.filter((s) => s.selected).length).toBe(3);
    expect(r.sentences.reduce((s, x) => s + x.score, 0)).toBeCloseTo(1, 4);
    expect(textRank('', 2).sentences).toEqual([]);
  });
  it('frequency summary', () => expect(frequencySummary(SUMMARIZATION_TEXT, 2).filter((s) => s.selected).length).toBe(2));
  it('RAKE extracts multi-word phrases', () => {
    const k = rake('Compatibility of systems of linear constraints over the set of natural numbers.');
    expect(k[0].phrase).toBe('linear constraints');
  });
  it('k-means groups the three topics', () => {
    const r = kmeansTopics(TOPIC_DOCS, 3, 1);
    expect(r.assignments.length).toBe(TOPIC_DOCS.length);
    expect(r.topics.reduce((s, t) => s + t.size, 0)).toBe(TOPIC_DOCS.length);
  });
  it('lexical QA ranks the answer sentence first', () => {
    const r = lexicalQA(QA_EXAMPLES[0].context, QA_EXAMPLES[0].question);
    expect(r[0].sentence).toContain('six encoder layers');
  });
  it('context fitting never exceeds capacity when possible', () => {
    const r = fitContext([
      { id: 'system', label: 'System', tokens: 100 }, { id: 'history', label: 'History', tokens: 500 },
      { id: 'retrieved', label: 'Retrieved', tokens: 400 }, { id: 'user', label: 'User', tokens: 50 }, { id: 'output', label: 'Output', tokens: 200 },
    ], 1000, 'drop-oldest-history');
    expect(r.used).toBe(1000);
    expect(r.segments.find((s) => s.id === 'history')!.dropped).toBe(250);
  });
});
