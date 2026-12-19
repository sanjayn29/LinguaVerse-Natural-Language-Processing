import { describe, expect, it } from 'vitest';
import { attentionTrace, causalMask, multiHeadAttention, randomHeadWeights, scaledDotProductAttention, toyEmbeddings } from './index';
import { layerNorm, lora, matrixRank, parameterCounts, positionalEncoding, transformerForwardTrace } from '../transformers';
import { architectureParams, gruStep, initGRU, initLSTM, initRNN, lstmManual, lstmStep, rnnTrace, trainSequenceRNN } from '../sequence-models';

const I2 = [[1, 0], [0, 1]];

describe('scaled dot-product attention', () => {
  it('matches a hand-computed example', () => {
    const Q = [[1, 0]];
    const K = [[1, 0], [0, 1]];
    const V = [[1, 2], [3, 4]];
    const r = scaledDotProductAttention(Q, K, V);
    const a = Math.exp(1 / Math.SQRT2);
    const w0 = a / (a + 1);
    expect(r.weights[0][0]).toBeCloseTo(w0, 10);
    expect(r.output[0][0]).toBeCloseTo(w0 * 1 + (1 - w0) * 3, 10);
    expect(r.weights[0].reduce((s, x) => s + x)).toBeCloseTo(1);
  });
  it('causal mask zeroes future positions', () => {
    const X = [[1, 0], [0, 1], [1, 1]];
    const r = scaledDotProductAttention(X, X, X, causalMask(3));
    expect(r.weights[0]).toEqual([1, 0, 0]);
    expect(r.weights[1][2]).toBe(0);
    expect(causalMask(2)).toEqual([[true, false], [true, true]]);
  });
  it('rejects invalid dimensions', () => {
    expect(() => scaledDotProductAttention([[1, 2]], [[1, 2, 3]], [[1]])).toThrow();
    expect(() => scaledDotProductAttention([[1, 2]], [[1, 2]], [[1], [2]])).toThrow();
    expect(() => scaledDotProductAttention([], [[1]], [[1]])).toThrow();
  });
  it('trace ends with output', () => {
    const tr = attentionTrace(['a', 'b'], I2, I2, I2, I2, true);
    expect(tr.at(-1)?.output).toBeDefined();
    expect(tr.some((s) => s.title.includes('mask'))).toBe(true);
  });
  it('multi-head concatenates heads', () => {
    const X = toyEmbeddings(['the', 'cat', 'sat'], 8);
    const { heads, Wo } = randomHeadWeights(8, 4, 2, 1);
    const r = multiHeadAttention(X, heads, Wo);
    expect(r.concat[0].length).toBe(8);
    expect(r.output.length).toBe(3);
  });
});

describe('transformer components', () => {
  it('positional encoding known values', () => {
    const pe = positionalEncoding(2, 4);
    expect(pe[0]).toEqual([0, 1, 0, 1]);
    expect(pe[1][0]).toBeCloseTo(Math.sin(1));
    expect(pe[1][1]).toBeCloseTo(Math.cos(1));
    expect(pe[1][2]).toBeCloseTo(Math.sin(1 / 100));
    expect(() => positionalEncoding(-1, 4)).toThrow();
  });
  it('layer norm gives zero mean, unit variance', () => {
    const [r] = layerNorm([[1, 2, 3, 4]]);
    expect(r.reduce((a, b) => a + b) / 4).toBeCloseTo(0, 10);
    expect(r.reduce((a, b) => a + b * b, 0) / 4).toBeCloseTo(1, 3);
  });
  it('forward pass produces a distribution for both norm placements', () => {
    for (const norm of ['pre', 'post'] as const) {
      const tr = transformerForwardTrace(['the', 'cat', 'sat'], { dModel: 8, numHeads: 2, dFF: 16, vocab: ['a', 'b', 'c', 'd'], seed: 1, norm, causal: true, activation: 'gelu' });
      const probs = tr.at(-1)!.current.probs!;
      expect(probs.reduce((a, b) => a + b)).toBeCloseTo(1);
    }
    expect(() => transformerForwardTrace(['x'], { dModel: 7, numHeads: 2, dFF: 8, vocab: ['a'], seed: 1, norm: 'pre', causal: false, activation: 'relu' })).toThrow();
  });
  it('parameter counts', () => {
    const p = parameterCounts({ dModel: 512, numHeads: 8, dFF: 2048, vocabSize: 1 });
    expect(p.attention).toBe(4 * 512 * 512);
    expect(p.ffn).toBe(512 * 2048 * 2 + 2048 + 512);
  });
  it('LoRA update has rank ≤ r and fewer params', () => {
    const W = Array.from({ length: 6 }, (_, i) => Array.from({ length: 6 }, (_, j) => (i === j ? 1 : 0)));
    const r = lora(W, 2, 4, 1);
    expect(matrixRank(r.delta)).toBeLessThanOrEqual(2);
    expect(r.loraParams).toBe(2 * 12);
    expect(r.fullParams).toBe(36);
    expect(lora(W, 1, 1, 1, 'zero').delta.flat().every((x) => x === 0)).toBe(true);
    expect(() => lora(W, 0, 1, 1)).toThrow();
  });
});

describe('sequence models', () => {
  it('RNN trace has one step per input and bounded hidden state', () => {
    const tr = rnnTrace([[1, 0], [0, 1], [1, 1]], initRNN(2, 3, 2, 1));
    expect(tr.length).toBe(3);
    tr.forEach((s) => s.current.h.forEach((v) => expect(Math.abs(v)).toBeLessThanOrEqual(1)));
  });
  it('LSTM gates are in (0,1) and cell update follows the formula', () => {
    const g = lstmStep([1, 0], [0, 0, 0], [0.5, -0.5, 0], initLSTM(2, 3, 1));
    for (const v of [...g.f, ...g.i, ...g.o]) expect(v > 0 && v < 1).toBe(true);
    g.c.forEach((c, k) => expect(c).toBeCloseTo(g.f[k] * g.cPrev[k] + g.i[k] * g.g[k]));
    expect(lstmManual(1, 0.5, 0, 1, 1).c).toBeCloseTo(0.5);
    expect(lstmManual(1, 0.5, 1, 0, 1).c).toBeCloseTo(1);
  });
  it('GRU interpolates between previous and candidate state', () => {
    const g = gruStep([1], [0.2, -0.3], initGRU(1, 2, 3));
    g.h.forEach((h, k) => expect(h).toBeCloseTo((1 - g.z[k]) * g.hPrev[k] + g.z[k] * g.hTilde[k]));
  });
  it('parameter counts', () => {
    expect(architectureParams('rnn', 10, 20)).toBe(20 * 30 + 20);
    expect(architectureParams('lstm', 10, 20)).toBe(4 * (20 * 30 + 20));
    expect(architectureParams('gru', 10, 20)).toBe(3 * (20 * 30 + 20));
  });
  it('BPTT training reduces loss on a sine wave', () => {
    const series = Array.from({ length: 30 }, (_, i) => Math.sin(i * 0.4));
    const r = trainSequenceRNN(series, 6, 150, 0.05, 1);
    expect(r.lossHistory.at(-1)!).toBeLessThan(r.lossHistory[0]);
    expect(r.lossHistory.every(Number.isFinite)).toBe(true);
  });
});
