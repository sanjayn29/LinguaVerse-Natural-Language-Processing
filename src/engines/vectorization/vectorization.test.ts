import { describe, expect, it } from 'vitest';
import { bowTrace, computeIdf, cosineBreakdown, CountVectorizer, ngrams, oneHot, tfidfReport, TfidfVectorizer } from './index';
import { cosine } from '../../utils/math';

describe('n-grams', () => {
  it('extracts bigrams', () => expect(ngrams(['a', 'b', 'c'], 2)).toEqual(['a b', 'b c']));
  it('returns empty for short input', () => expect(ngrams(['a'], 2)).toEqual([]));
  it('rejects n < 1', () => expect(() => ngrams(['a'], 0)).toThrow());
});

describe('bag of words', () => {
  it('builds sorted vocabulary and counts', () => {
    const cv = new CountVectorizer().fit(['the cat sat', 'the cat the dog']);
    expect(cv.vocabulary).toEqual(['cat', 'dog', 'sat', 'the']);
    expect(cv.transform(['the cat the dog'])[0]).toEqual([1, 1, 0, 2]);
  });
  it('ignores unseen words at transform time (no leakage)', () => {
    const cv = new CountVectorizer().fit(['hello world']);
    expect(cv.transformOne('hello unseen')).toEqual([1, 0]);
  });
  it('handles empty vocabulary', () => {
    const cv = new CountVectorizer().fit(['', '!!!']);
    expect(cv.vocabulary).toEqual([]);
    expect(cv.transformOne('anything')).toEqual([]);
  });
  it('binary mode', () => {
    const cv = new CountVectorizer({ binary: true }).fit(['a a b']);
    expect(cv.transformOne('a a b')).toEqual([1, 1]);
  });
  it('trace ends with matrix', () => {
    const tr = bowTrace(['a b', 'b c']);
    expect(tr.at(-1)?.output).toEqual([[1, 1, 0], [0, 1, 1]]);
  });
});

describe('TF-IDF', () => {
  it('matches scikit-learn smooth idf', () => {
    // n=3, df=1 → ln(4/2)+1
    expect(computeIdf(1, 3, 'smooth')).toBeCloseTo(Math.log(2) + 1, 10);
    expect(computeIdf(3, 3, 'smooth')).toBeCloseTo(1, 10);
    expect(computeIdf(1, 3, 'standard')).toBeCloseTo(Math.log(3) + 1, 10);
  });
  it('reproduces the scikit-learn documentation example weights', () => {
    const corpus = ['This is the first document.', 'This document is the second document.', 'And this is the third one.', 'Is this the first document?'];
    const r = tfidfReport(corpus);
    expect(r.vocabulary).toEqual(['and', 'document', 'first', 'is', 'one', 'second', 'the', 'third', 'this']);
    // values from the scikit-learn TfidfVectorizer docs
    const row0 = r.weights[0].map((x) => Number(x.toFixed(8)));
    expect(row0[1]).toBeCloseTo(0.46979139, 6);
    expect(row0[2]).toBeCloseTo(0.58028582, 6);
    expect(row0[3]).toBeCloseTo(0.38408524, 6);
  });
  it('l2-normalized rows have unit length', () => {
    const v = new TfidfVectorizer().fit(['a b c', 'a d']);
    const row = v.transformOne('a b c');
    expect(Math.hypot(...row)).toBeCloseTo(1, 10);
  });
});

describe('cosine similarity', () => {
  it('identical docs → 1, disjoint → 0', () => {
    expect(cosineBreakdown('nlp is fun', 'nlp is fun').similarity).toBeCloseTo(1);
    expect(cosineBreakdown('apple', 'banana').similarity).toBe(0);
  });
  it('handles zero vectors safely', () => {
    expect(cosine([0, 0], [1, 2])).toBe(0);
    const b = cosineBreakdown('', 'text');
    expect(b.zeroVector).toBe(true);
    expect(Number.isNaN(b.similarity)).toBe(false);
  });
  it('known value', () => expect(cosine([1, 2, 3], [4, 5, 6])).toBeCloseTo(32 / (Math.sqrt(14) * Math.sqrt(77)), 10));
});

describe('one-hot', () => {
  it('encodes each token as a unit vector', () => {
    const { vocabulary, vectors } = oneHot(['b', 'a', 'b']);
    expect(vocabulary).toEqual(['a', 'b']);
    expect(vectors).toEqual([[0, 1], [1, 0], [0, 1]]);
  });
});
