import { makeTracer, type Trace } from '../../types/trace';
import { matmul, softmax, transpose, validateMatrix, shape, type Matrix } from '../../utils/math';
import { createRng, randomMatrix } from '../../utils/random';

export function causalMask(n: number): boolean[][] {
  return Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => j <= i));
}

export function paddingMask(n: number, validLength: number): boolean[][] {
  return Array.from({ length: n }, () => Array.from({ length: n }, (_, j) => j < validLength));
}

export interface AttentionResult {
  Q: Matrix;
  K: Matrix;
  V: Matrix;
  scores: Matrix; // QKᵀ
  scaled: Matrix; // QKᵀ/√dk
  masked: Matrix; // with −∞
  weights: Matrix; // softmax rows
  output: Matrix; // weights · V
  dk: number;
}

/** Scaled dot-product attention: softmax(QKᵀ/√d_k + mask) V. mask[i][j] = false blocks position j for query i. */
export function scaledDotProductAttention(Q: Matrix, K: Matrix, V: Matrix, mask?: boolean[][]): AttentionResult {
  validateMatrix(Q, 'Q');
  validateMatrix(K, 'K');
  validateMatrix(V, 'V');
  const [nq, dq] = shape(Q);
  const [nk, dk] = shape(K);
  const [nv] = shape(V);
  if (dq !== dk) throw new Error(`Query dimension ${dq} ≠ key dimension ${dk}`);
  if (nk !== nv) throw new Error(`Number of keys ${nk} ≠ number of values ${nv}`);
  if (mask && (mask.length !== nq || mask[0].length !== nk)) throw new Error('Mask shape must be (queries × keys)');
  const scores = matmul(Q, transpose(K));
  const s = Math.sqrt(dk);
  const scaled = scores.map((r) => r.map((x) => x / s));
  const masked = scaled.map((r, i) => r.map((x, j) => (mask && !mask[i][j] ? -Infinity : x)));
  const weights = masked.map((r) => softmax(r));
  const output = matmul(weights, V);
  return { Q, K, V, scores, scaled, masked, weights, output, dk };
}

export interface AttentionTraceState {
  tokens: string[];
  X: Matrix;
  Wq: Matrix;
  Wk: Matrix;
  Wv: Matrix;
  Q?: Matrix;
  K?: Matrix;
  V?: Matrix;
  scores?: Matrix;
  scaled?: Matrix;
  masked?: Matrix;
  weights?: Matrix;
  output?: Matrix;
  focusRow?: number;
}

export function attentionTrace(tokens: string[], X: Matrix, Wq: Matrix, Wk: Matrix, Wv: Matrix, useCausalMask = false): Trace<AttentionTraceState> {
  if (X.length !== tokens.length) throw new Error('One embedding row per token is required');
  const t = makeTracer<AttentionTraceState>();
  const base = { tokens, X, Wq, Wk, Wv };
  t.push({ title: 'Input embeddings X', current: base, explanation: `Each of the ${tokens.length} tokens is a ${X[0].length}-dimensional vector (rows of X).`, codeLine: 1, activeComponents: ['X'], variables: { 'shape(X)': `${X.length}×${X[0].length}` } });
  const Q = matmul(X, Wq);
  const K = matmul(X, Wk);
  const V = matmul(X, Wv);
  t.push({ title: 'Project to Q, K, V', current: { ...base, Q, K, V }, operation: 'Q = XW_Q,  K = XW_K,  V = XW_V', explanation: 'Three learned linear projections give every token a query (what it is looking for), a key (what it offers) and a value (the information it passes on).', codeLine: 2, activeComponents: ['Q', 'K', 'V'], variables: { 'shape(Q)': `${Q.length}×${Q[0].length}`, 'shape(K)': `${K.length}×${K[0].length}` } });
  const r = scaledDotProductAttention(Q, K, V, useCausalMask ? causalMask(tokens.length) : undefined);
  t.push({ title: 'Dot products QKᵀ', current: { ...base, Q, K, V, scores: r.scores }, operation: 'score_ij = q_i · k_j', explanation: 'Each query is compared with every key. A larger dot product means the key matches the query better.', codeLine: 3, activeComponents: ['scores'] });
  t.push({ title: `Scale by √d_k = ${Math.sqrt(r.dk).toFixed(3)}`, current: { ...base, Q, K, V, scores: r.scores, scaled: r.scaled }, operation: `score / √${r.dk}`, explanation: 'Without scaling, dot products grow with dimension and push softmax into regions with tiny gradients.', codeLine: 4, activeComponents: ['scaled'] });
  if (useCausalMask)
    t.push({ title: 'Apply causal mask', current: { ...base, Q, K, V, scores: r.scores, scaled: r.scaled, masked: r.masked }, operation: 'score_ij = −∞ for j > i', explanation: 'Future positions are set to −∞ so that after softmax they receive exactly zero weight. A token cannot look ahead during autoregressive generation.', codeLine: 5, activeComponents: ['mask'] });
  t.push({ title: 'Softmax per row', current: { ...base, Q, K, V, scores: r.scores, scaled: r.scaled, masked: r.masked, weights: r.weights }, operation: 'α_ij = exp(s_ij) / Σ_k exp(s_ik)', explanation: 'Each row becomes a probability distribution: how much token i attends to each token j. Each row sums to 1.', codeLine: 6, activeComponents: ['weights'] });
  tokens.forEach((tok, i) => {
    t.push({
      title: `Output for “${tok}”`,
      current: { ...base, Q, K, V, scores: r.scores, scaled: r.scaled, masked: r.masked, weights: r.weights, output: r.output.slice(0, i + 1), focusRow: i },
      operation: `z_${i} = Σ_j α_${i}j v_j`,
      explanation: `The new representation of "${tok}" is a weighted average of all value vectors, using row ${i + 1} of the attention weights.`,
      codeLine: 7,
      activeTokens: [i],
      activeComponents: ['output'],
    });
  });
  t.push({ title: 'Attention output Z', current: { ...base, Q, K, V, scores: r.scores, scaled: r.scaled, masked: r.masked, weights: r.weights, output: r.output }, explanation: 'Z has one context-aware vector per token: Attention(Q,K,V) = softmax(QKᵀ/√d_k)V.', output: r.output, codeLine: 8 });
  return t.steps;
}

export interface MultiHeadResult {
  heads: AttentionResult[];
  concat: Matrix;
  output: Matrix;
  Wo: Matrix;
}

export interface HeadWeights {
  Wq: Matrix;
  Wk: Matrix;
  Wv: Matrix;
}

export function randomHeadWeights(dModel: number, dHead: number, numHeads: number, seed: number): { heads: HeadWeights[]; Wo: Matrix } {
  const rng = createRng(seed);
  const std = 1 / Math.sqrt(dModel);
  const heads = Array.from({ length: numHeads }, () => ({ Wq: randomMatrix(dModel, dHead, rng, std * 1.6), Wk: randomMatrix(dModel, dHead, rng, std * 1.6), Wv: randomMatrix(dModel, dHead, rng, std) }));
  return { heads, Wo: randomMatrix(dHead * numHeads, dModel, rng, 1 / Math.sqrt(dHead * numHeads)) };
}

export function multiHeadAttention(X: Matrix, heads: HeadWeights[], Wo: Matrix, mask?: boolean[][]): MultiHeadResult {
  const results = heads.map((h) => scaledDotProductAttention(matmul(X, h.Wq), matmul(X, h.Wk), matmul(X, h.Wv), mask));
  const concat = X.map((_, i) => results.flatMap((r) => r.output[i]));
  return { heads: results, concat, output: matmul(concat, Wo), Wo };
}

/** Deterministic toy embeddings for a list of tokens (hash-seeded). Clearly NOT trained embeddings. */
export function toyEmbeddings(tokens: string[], dim: number, seed = 1): Matrix {
  return tokens.map((tok) => {
    let h = seed;
    for (const ch of tok.toLowerCase()) h = Math.imul(h ^ ch.codePointAt(0)!, 2654435761) >>> 0;
    const rng = createRng(h);
    return Array.from({ length: dim }, () => Math.round((rng() * 2 - 1) * 100) / 100);
  });
}
