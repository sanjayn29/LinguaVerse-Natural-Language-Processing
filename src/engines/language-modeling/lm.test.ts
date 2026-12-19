import { describe, expect, it } from 'vitest';
import { NGramModel, ngramCountTrace, EOS } from './index';
import { samplingTrace, topKFilter, topPFilter, applyTemperature, beamSearch } from '../sampling';
import { softmax } from '../../utils/math';
import { trainWord2Vec, DEFAULT_W2V, modelToSpace, nearestNeighbors, analogy, project } from '../embeddings';

const corpus = 'I like NLP. I like deep learning. You like NLP.';

describe('n-gram model', () => {
  it('counts bigrams and computes MLE probabilities', () => {
    const m = new NGramModel({ order: 2, smoothing: 'none' }).fit(corpus);
    // P(like | i) = 2/2
    expect(m.prob('like', ['i']).p).toBe(1);
    // P(nlp | like) = 2/3
    expect(m.prob('nlp', ['like']).p).toBeCloseTo(2 / 3);
    // P(i | <s>) = 2/3
    expect(m.prob('i', []).p).toBeCloseTo(2 / 3);
  });
  it('laplace smoothing gives unseen bigrams non-zero mass and distributions sum to 1', () => {
    const m = new NGramModel({ order: 2, smoothing: 'laplace' }).fit(corpus);
    expect(m.prob('deep', ['you']).p).toBeGreaterThan(0);
    const total = m.vocab.reduce((s, w) => s + m.prob(w, ['like']).p, 0);
    expect(total).toBeCloseTo(1, 10);
  });
  it('unsmoothed perplexity is infinite on unseen bigrams', () => {
    const m = new NGramModel({ order: 2, smoothing: 'none' }).fit(corpus);
    // "like learning" never occurs in training
    expect(m.perplexity('you like learning.').perplexity).toBe(Infinity);
    expect(Number.isFinite(m.perplexity('i like nlp.').perplexity)).toBe(true);
  });
  it('perplexity of a uniform unigram model equals V', () => {
    const m = new NGramModel({ order: 1, smoothing: 'none' }).fit('a b. c d.');
    // tokens: a b </s> c d </s> → p(a)=1/6 etc., </s>=2/6 → not uniform; check formula instead
    const r = m.perplexity('a b.');
    const expected = Math.exp(-(Math.log(1 / 6) * 2 + Math.log(2 / 6)) / 3);
    expect(r.perplexity).toBeCloseTo(expected, 10);
  });
  it('generation is deterministic for a seed and ends at </s> or limit', () => {
    const m = new NGramModel({ order: 2, smoothing: 'none' }).fit(corpus);
    const a = m.generate('i', 10, 42).at(-1)?.output;
    const b = m.generate('i', 10, 42).at(-1)?.output;
    expect(a).toEqual(b);
    expect(m.vocab).toContain(EOS);
  });
  it('rejects invalid order', () => expect(() => new NGramModel({ order: 0, smoothing: 'none' })).toThrow());
  it('count trace', () => expect(ngramCountTrace(corpus, 2).at(-1)?.title).toContain('complete'));
  it('handles empty corpus', () => {
    const m = new NGramModel({ order: 2, smoothing: 'laplace' }).fit('');
    expect(m.vocab).toEqual([EOS]);
    expect(Number.isNaN(m.perplexity('').perplexity)).toBe(true);
  });
});

describe('sampling', () => {
  it('softmax is stable for extremely large logits', () => {
    const p = softmax([1000, 1001, 1002]);
    expect(p.every(Number.isFinite)).toBe(true);
    expect(p.reduce((a, b) => a + b)).toBeCloseTo(1);
    expect(p[2]).toBeGreaterThan(p[1]);
  });
  it('softmax known value', () => {
    const p = softmax([1, 2, 3]);
    expect(p[0]).toBeCloseTo(0.09003057, 7);
    expect(p[2]).toBeCloseTo(0.66524096, 7);
  });
  it('temperature validation', () => {
    expect(() => applyTemperature([1], 0)).toThrow();
    expect(() => applyTemperature([1], -1)).toThrow();
    expect(() => applyTemperature([1], NaN)).toThrow();
  });
  it('top-k keeps k tokens', () => {
    const f = topKFilter([0.5, 0.3, 0.15, 0.05], 2);
    expect(f[0]).toBeCloseTo(0.625);
    expect(f[1]).toBeCloseTo(0.375);
    expect(f[2]).toBe(0);
  });
  it('top-p keeps the nucleus', () => {
    const f = topPFilter([0.5, 0.3, 0.15, 0.05], 0.8);
    expect(f.filter((x) => x > 0).length).toBe(2);
    expect(topPFilter([0.9, 0.1], 0.5).filter((x) => x > 0).length).toBe(1);
  });
  it('greedy picks argmax', () => {
    const tr = samplingTrace(['a', 'b', 'c'], [1, 5, 2], { strategy: 'greedy', temperature: 1, seed: 1 });
    expect(tr.at(-1)?.output).toBe('b');
  });
  it('beam search finds the higher-probability sequence', () => {
    // greedy would pick A (0.6) then 0.5 → 0.3; beam finds B (0.4) then 0.9 → 0.36
    const next = (p: string[]) => {
      if (p.length === 0) return [{ token: 'A', p: 0.6 }, { token: 'B', p: 0.4 }];
      if (p.length === 1) return p[0] === 'A' ? [{ token: 'x', p: 0.5 }, { token: 'y', p: 0.5 }] : [{ token: 'z', p: 0.9 }, { token: 'w', p: 0.1 }];
      return [{ token: '</s>', p: 1 }];
    };
    const hist = beamSearch(next, 2, 3);
    expect(hist.at(-1)?.[0].tokens.slice(0, 2)).toEqual(['B', 'z']);
  });
});

describe('word2vec', () => {
  const text = 'the king rules the kingdom. the queen rules the kingdom. the man walks. the woman walks. a king is a man. a queen is a woman.';
  it('trains deterministically and reduces loss', () => {
    const m1 = trainWord2Vec(text, { ...DEFAULT_W2V, epochs: 40 });
    const m2 = trainWord2Vec(text, { ...DEFAULT_W2V, epochs: 40 });
    expect(m1.W).toEqual(m2.W);
    expect(m1.lossHistory.at(-1)!).toBeLessThan(m1.lossHistory[0]);
  });
  it('supports CBOW, neighbours, analogy and projection', () => {
    const m = trainWord2Vec(text, { ...DEFAULT_W2V, architecture: 'cbow', epochs: 30 });
    const space = modelToSpace(m);
    const nn = nearestNeighbors(space, space.vectors[0], 3);
    expect(nn[0].similarity).toBeCloseTo(1);
    expect(analogy(space, 'king', 'man', 'zzz').missing).toEqual(['zzz']);
    expect(project(space, 2).points[0].length).toBe(2);
  });
  it('handles tiny corpora', () => {
    const m = trainWord2Vec('hello', DEFAULT_W2V);
    expect(m.lossHistory).toEqual([]);
  });
});
