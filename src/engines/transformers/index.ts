import { makeTracer, type Trace } from '../../types/trace';
import { gelu, matAdd, matmul, relu, softmax, type Matrix } from '../../utils/math';
import { createRng, randomMatrix } from '../../utils/random';
import { causalMask, multiHeadAttention, randomHeadWeights, toyEmbeddings, type HeadWeights } from '../attention';

/** Sinusoidal positional encoding (Vaswani et al., 2017): PE(pos,2i)=sin(pos/10000^(2i/d)), PE(pos,2i+1)=cos(…). */
export function positionalEncoding(seqLen: number, dModel: number): Matrix {
  if (!Number.isInteger(seqLen) || seqLen < 0 || !Number.isInteger(dModel) || dModel < 1) throw new Error('Invalid positional encoding size');
  return Array.from({ length: seqLen }, (_, pos) =>
    Array.from({ length: dModel }, (_, j) => {
      const i = Math.floor(j / 2);
      const angle = pos / Math.pow(10000, (2 * i) / dModel);
      return j % 2 === 0 ? Math.sin(angle) : Math.cos(angle);
    }),
  );
}

/** Layer normalization over the feature dimension (γ=1, β=0 unless given). */
export function layerNorm(X: Matrix, eps = 1e-5, gamma?: number[], beta?: number[]): Matrix {
  return X.map((row) => {
    const mu = row.reduce((a, b) => a + b, 0) / row.length;
    const variance = row.reduce((a, b) => a + (b - mu) ** 2, 0) / row.length;
    const inv = 1 / Math.sqrt(variance + eps);
    return row.map((x, j) => (x - mu) * inv * (gamma?.[j] ?? 1) + (beta?.[j] ?? 0));
  });
}

export interface FFNWeights {
  W1: Matrix;
  b1: number[];
  W2: Matrix;
  b2: number[];
}

export function feedForward(X: Matrix, w: FFNWeights, activation: 'relu' | 'gelu' = 'relu'): { hidden: Matrix; activated: Matrix; output: Matrix } {
  const hidden = matmul(X, w.W1).map((r) => r.map((x, j) => x + w.b1[j]));
  const activated = hidden.map((r) => r.map(activation === 'relu' ? relu : gelu));
  const output = matmul(activated, w.W2).map((r) => r.map((x, j) => x + w.b2[j]));
  return { hidden, activated, output };
}

export interface ToyTransformerConfig {
  dModel: number;
  numHeads: number;
  dFF: number;
  vocab: string[];
  seed: number;
  norm: 'post' | 'pre';
  causal: boolean;
  activation: 'relu' | 'gelu';
}

export interface ToyTransformerWeights {
  heads: HeadWeights[];
  Wo: Matrix;
  ffn: FFNWeights;
  Wout: Matrix; // dModel × |vocab|
}

export function initToyTransformer(cfg: ToyTransformerConfig): ToyTransformerWeights {
  if (cfg.dModel % cfg.numHeads !== 0) throw new Error('d_model must be divisible by the number of heads');
  const dHead = cfg.dModel / cfg.numHeads;
  const { heads, Wo } = randomHeadWeights(cfg.dModel, dHead, cfg.numHeads, cfg.seed);
  const rng = createRng(cfg.seed + 101);
  return {
    heads,
    Wo,
    ffn: { W1: randomMatrix(cfg.dModel, cfg.dFF, rng, 1 / Math.sqrt(cfg.dModel)), b1: new Array(cfg.dFF).fill(0), W2: randomMatrix(cfg.dFF, cfg.dModel, rng, 1 / Math.sqrt(cfg.dFF)), b2: new Array(cfg.dModel).fill(0) },
    Wout: randomMatrix(cfg.dModel, cfg.vocab.length, rng, 1 / Math.sqrt(cfg.dModel)),
  };
}

export function parameterCounts(cfg: Pick<ToyTransformerConfig, 'dModel' | 'numHeads' | 'dFF'> & { vocabSize: number }) {
  const d = cfg.dModel;
  return {
    embeddings: cfg.vocabSize * d,
    attention: 3 * d * d + d * d, // Q,K,V projections (all heads) + output projection (biases omitted in this toy model)
    layerNorm: 2 * 2 * d, // two LayerNorms with γ and β
    ffn: d * cfg.dFF + cfg.dFF + cfg.dFF * d + d,
    outputProjection: d * cfg.vocabSize,
  };
}

export interface TransformerLayerInfo {
  id: string;
  name: string;
  inputShape: string;
  outputShape: string;
  operation: string;
  params: number;
  purpose: string;
  activations: Matrix;
}

export interface TransformerState {
  tokens: string[];
  layers: TransformerLayerInfo[];
  active: string;
  attentionWeights?: Matrix[];
  probs?: number[];
}

/**
 * Deterministic forward pass of ONE Transformer block with RANDOM (untrained) weights.
 * Shapes and operations are exactly those of a real block; numeric values carry no linguistic meaning.
 */
export function transformerForwardTrace(tokens: string[], cfg: ToyTransformerConfig): Trace<TransformerState> {
  if (tokens.length === 0) throw new Error('Enter at least one token');
  const w = initToyTransformer(cfg);
  const n = tokens.length;
  const d = cfg.dModel;
  const pc = parameterCounts({ ...cfg, vocabSize: cfg.vocab.length });
  const t = makeTracer<TransformerState>();
  const layers: TransformerLayerInfo[] = [];
  const push = (info: TransformerLayerInfo, explanation: string, extra: Partial<TransformerState> = {}, codeLine?: number) => {
    layers.push(info);
    t.push({ title: info.name, current: { tokens, layers: [...layers], active: info.id, ...extra }, explanation, operation: info.operation, activeComponents: [info.id], codeLine, variables: { input: info.inputShape, output: info.outputShape, params: info.params } });
  };
  push({ id: 'tokens', name: 'Tokenization', inputShape: 'text', outputShape: `[${n}]`, operation: 'split into tokens → ids', params: 0, purpose: 'Converts text to a sequence of discrete ids.', activations: [] }, `${n} tokens.`, {}, 1);
  const E = toyEmbeddings(tokens, d, cfg.seed);
  push({ id: 'embed', name: 'Token Embeddings', inputShape: `[${n}]`, outputShape: `[${n}×${d}]`, operation: 'lookup rows of E ∈ ℝ^{|V|×d}', params: pc.embeddings, purpose: 'Maps each id to a learned dense vector.', activations: E }, 'Each token id selects one row of the embedding matrix.', {}, 2);
  const P = positionalEncoding(n, d);
  const X0 = matAdd(E, P);
  push({ id: 'pos', name: 'Positional Encoding', inputShape: `[${n}×${d}]`, outputShape: `[${n}×${d}]`, operation: 'X = E + PE', params: 0, purpose: 'Injects order information; attention alone is permutation-invariant.', activations: X0 }, 'Sinusoidal position vectors are added element-wise.', {}, 3);
  const mask = cfg.causal ? causalMask(n) : undefined;
  const attnIn = cfg.norm === 'pre' ? layerNorm(X0) : X0;
  if (cfg.norm === 'pre') push({ id: 'ln1', name: 'LayerNorm (pre)', inputShape: `[${n}×${d}]`, outputShape: `[${n}×${d}]`, operation: '(x−μ)/√(σ²+ε)·γ+β', params: 2 * d, purpose: 'Normalizes each token vector before the sub-layer (Pre-LN).', activations: attnIn }, 'Pre-normalization: normalize before attention.', {}, 4);
  const mha = multiHeadAttention(attnIn, w.heads, w.Wo, mask);
  push({ id: 'attn', name: `Multi-Head ${cfg.causal ? 'Masked ' : ''}Self-Attention`, inputShape: `[${n}×${d}]`, outputShape: `[${n}×${d}]`, operation: `concat(head₁..head${cfg.numHeads})W_O, head = softmax(QKᵀ/√${d / cfg.numHeads})V`, params: pc.attention, purpose: 'Mixes information between tokens.', activations: mha.output }, `${cfg.numHeads} heads run in parallel on ${d / cfg.numHeads}-d projections, then their outputs are concatenated and projected.`, { attentionWeights: mha.heads.map((h) => h.weights) }, 5);
  const res1 = matAdd(X0, mha.output);
  push({ id: 'res1', name: 'Residual Connection', inputShape: `2×[${n}×${d}]`, outputShape: `[${n}×${d}]`, operation: 'X + Attention(X)', params: 0, purpose: 'Lets gradients and the original signal flow around the sub-layer.', activations: res1 }, 'The sub-layer input is added back to its output.', { attentionWeights: mha.heads.map((h) => h.weights) }, 6);
  let H1 = res1;
  if (cfg.norm === 'post') {
    H1 = layerNorm(res1);
    push({ id: 'ln1', name: 'LayerNorm (post)', inputShape: `[${n}×${d}]`, outputShape: `[${n}×${d}]`, operation: 'LN(X + Attention(X))', params: 2 * d, purpose: 'Normalizes after the residual addition (Post-LN, as in the original paper).', activations: H1 }, 'Post-normalization: each token vector gets zero mean and unit variance.', { attentionWeights: mha.heads.map((h) => h.weights) }, 7);
  }
  const ffnIn = cfg.norm === 'pre' ? layerNorm(H1) : H1;
  if (cfg.norm === 'pre') push({ id: 'ln2', name: 'LayerNorm (pre)', inputShape: `[${n}×${d}]`, outputShape: `[${n}×${d}]`, operation: 'LN(x)', params: 2 * d, purpose: 'Normalizes before the FFN.', activations: ffnIn }, 'Pre-normalization before the feed-forward network.', {}, 8);
  const ffn = feedForward(ffnIn, w.ffn, cfg.activation);
  push({ id: 'ffn', name: 'Feed-Forward Network', inputShape: `[${n}×${d}]`, outputShape: `[${n}×${d}]`, operation: `${cfg.activation.toUpperCase()}(xW₁+b₁)W₂+b₂  (${d}→${cfg.dFF}→${d})`, params: pc.ffn, purpose: 'Applies the same 2-layer MLP to each position independently.', activations: ffn.output }, `Each token vector is expanded to ${cfg.dFF} dimensions, passed through ${cfg.activation.toUpperCase()}, and projected back to ${d}.`, {}, 9);
  const res2 = matAdd(H1, ffn.output);
  push({ id: 'res2', name: 'Residual Connection', inputShape: `2×[${n}×${d}]`, outputShape: `[${n}×${d}]`, operation: 'H + FFN(H)', params: 0, purpose: 'Second skip connection.', activations: res2 }, 'Add the FFN input back.', {}, 10);
  const out = cfg.norm === 'post' ? layerNorm(res2) : layerNorm(res2);
  push({ id: 'ln2out', name: cfg.norm === 'post' ? 'LayerNorm (post)' : 'Final LayerNorm', inputShape: `[${n}×${d}]`, outputShape: `[${n}×${d}]`, operation: 'LN(·)', params: 2 * d, purpose: 'Normalizes the block output.', activations: out }, cfg.norm === 'post' ? 'Post-LN after the second residual.' : 'Pre-LN models apply one final LayerNorm before the output head.', {}, 11);
  const logits = matmul([out[n - 1]], w.Wout)[0];
  const probs = softmax(logits);
  push({ id: 'output', name: 'Output Projection + Softmax', inputShape: `[${d}]`, outputShape: `[${cfg.vocab.length}]`, operation: 'softmax(h_last · W_out)', params: pc.outputProjection, purpose: 'Turns the last hidden state into a distribution over the vocabulary.', activations: [probs] }, 'Because the weights are random and untrained, this distribution is meaningless — a trained model would put high probability on plausible next tokens.', { probs }, 12);
  return t.steps;
}

/* ------------------------------- LoRA ------------------------------- */

export interface LoraResult {
  W: Matrix;
  A: Matrix; // r × k
  B: Matrix; // d × r
  delta: Matrix; // (α/r)·BA
  merged: Matrix;
  fullParams: number;
  loraParams: number;
  rank: number;
}

/** LoRA (Hu et al., 2021): W' = W + (α/r)·B·A with B ∈ ℝ^{d×r}, A ∈ ℝ^{r×k}; W stays frozen. */
export function lora(W: Matrix, rank: number, alpha: number, seed: number, initB: 'zero' | 'random' = 'random'): LoraResult {
  const d = W.length;
  const k = W[0].length;
  if (!Number.isInteger(rank) || rank < 1 || rank > Math.min(d, k)) throw new Error(`Rank must be an integer between 1 and ${Math.min(d, k)}`);
  const rng = createRng(seed);
  const A = randomMatrix(rank, k, rng, 0.5);
  const B = initB === 'zero' ? Array.from({ length: d }, () => new Array(rank).fill(0)) : randomMatrix(d, rank, rng, 0.5);
  const s = alpha / rank;
  const delta = matmul(B, A).map((r) => r.map((x) => x * s));
  return { W, A, B, delta, merged: matAdd(W, delta), fullParams: d * k, loraParams: rank * (d + k), rank };
}

/** Numerical rank via Gaussian elimination (tolerance 1e-9). */
export function matrixRank(M: Matrix): number {
  const A = M.map((r) => r.slice());
  const rows = A.length;
  const cols = A[0]?.length ?? 0;
  let rank = 0;
  for (let c = 0; c < cols && rank < rows; c++) {
    let p = rank;
    for (let r = rank + 1; r < rows; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    if (Math.abs(A[p][c]) < 1e-9) continue;
    [A[rank], A[p]] = [A[p], A[rank]];
    for (let r = 0; r < rows; r++) {
      if (r === rank) continue;
      const f = A[r][c] / A[rank][c];
      for (let j = c; j < cols; j++) A[r][j] -= f * A[rank][j];
    }
    rank++;
  }
  return rank;
}
