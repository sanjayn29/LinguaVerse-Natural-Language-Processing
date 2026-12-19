import { makeTracer, type Trace } from '../../types/trace';
import { softmax } from '../../utils/math';
import { createRng, sampleIndex } from '../../utils/random';

export type DecodingStrategy = 'greedy' | 'sample' | 'top-k' | 'top-p';

export interface SamplingOptions {
  temperature: number;
  topK?: number;
  topP?: number;
  strategy: DecodingStrategy;
  seed: number;
}

export function validateTemperature(t: number): number {
  if (!Number.isFinite(t) || t <= 0) throw new Error('Temperature must be a positive finite number (use greedy decoding for T → 0).');
  return t;
}

export function applyTemperature(logits: number[], temperature: number): number[] {
  validateTemperature(temperature);
  return logits.map((l) => l / temperature);
}

/** Keep the k highest-probability tokens; renormalize. Ties at the boundary are broken by index order. */
export function topKFilter(probs: number[], k: number): number[] {
  if (!Number.isInteger(k) || k < 1) throw new Error('k must be a positive integer');
  const order = probs.map((p, i) => [p, i] as const).sort((a, b) => b[0] - a[0] || a[1] - b[1]);
  const keep = new Set(order.slice(0, k).map(([, i]) => i));
  const filtered = probs.map((p, i) => (keep.has(i) ? p : 0));
  const s = filtered.reduce((a, b) => a + b, 0);
  return filtered.map((p) => (s > 0 ? p / s : 0));
}

/** Nucleus sampling: smallest set of tokens whose cumulative probability ≥ p (always keeps at least one). */
export function topPFilter(probs: number[], p: number): number[] {
  if (!(p > 0 && p <= 1)) throw new Error('top-p must be in (0, 1]');
  const order = probs.map((q, i) => [q, i] as const).sort((a, b) => b[0] - a[0] || a[1] - b[1]);
  const keep = new Set<number>();
  let cum = 0;
  for (const [q, i] of order) {
    keep.add(i);
    cum += q;
    if (cum >= p - 1e-12) break;
  }
  const filtered = probs.map((q, i) => (keep.has(i) ? q : 0));
  const s = filtered.reduce((a, b) => a + b, 0);
  return filtered.map((q) => q / s);
}

export interface SamplingState {
  logits: number[];
  scaled?: number[];
  probs?: number[];
  filtered?: number[];
  chosen?: number;
}

export function samplingTrace(vocab: string[], logits: number[], opts: SamplingOptions): Trace<SamplingState> {
  if (vocab.length !== logits.length) throw new Error('Vocabulary and logits must have equal length');
  const t = makeTracer<SamplingState>();
  t.push({ title: 'Logits', current: { logits }, explanation: 'Raw, unnormalized scores from the model\'s final layer — one per vocabulary token.', codeLine: 1, activeComponents: ['logits'] });
  const greedy = opts.strategy === 'greedy';
  const T = greedy ? 1 : opts.temperature;
  validateTemperature(T);
  const scaled = logits.map((l) => l / T);
  t.push({
    title: `Temperature T = ${T}`,
    current: { logits, scaled },
    operation: 'z_i / T',
    explanation: greedy ? 'Greedy decoding ignores temperature (argmax is unchanged by positive scaling).' : T < 1 ? 'T < 1 sharpens the distribution — the top token becomes more dominant.' : T > 1 ? 'T > 1 flattens the distribution — rare tokens become more likely.' : 'T = 1 leaves the logits unchanged.',
    codeLine: 2,
    activeComponents: ['temperature'],
  });
  const probs = softmax(scaled);
  t.push({ title: 'Softmax', current: { logits, scaled, probs }, operation: 'p_i = exp(z_i/T) / Σ_j exp(z_j/T)', explanation: 'Softmax turns scores into probabilities that sum to 1 (computed stably by subtracting the max logit first).', codeLine: 3, activeComponents: ['softmax'] });
  let filtered = probs;
  if (opts.strategy === 'top-k') filtered = topKFilter(probs, Math.min(opts.topK ?? 5, vocab.length));
  if (opts.strategy === 'top-p') filtered = topPFilter(probs, opts.topP ?? 0.9);
  const kept = filtered.filter((p) => p > 0).length;
  t.push({
    title: opts.strategy === 'top-k' ? `Top-K filter (K=${opts.topK})` : opts.strategy === 'top-p' ? `Top-P filter (P=${opts.topP})` : 'No filtering',
    current: { logits, scaled, probs, filtered },
    explanation: opts.strategy === 'top-k' ? `Only the ${kept} most likely tokens are kept, then renormalized.` : opts.strategy === 'top-p' ? `Keep the smallest set of tokens whose cumulative probability reaches ${opts.topP}: ${kept} token(s) kept and renormalized.` : 'All tokens remain candidates.',
    codeLine: 4,
    activeComponents: ['filter'],
    variables: { candidates: kept },
  });
  const rng = createRng(opts.seed);
  const chosen = greedy ? filtered.indexOf(Math.max(...filtered)) : sampleIndex(filtered, rng);
  t.push({
    title: `Select “${vocab[chosen]}”`,
    current: { logits, scaled, probs, filtered, chosen },
    decision: greedy ? `argmax → "${vocab[chosen]}"` : `Random draw with seed ${opts.seed} → "${vocab[chosen]}" (p = ${filtered[chosen].toFixed(3)})`,
    explanation: greedy ? 'Greedy decoding always picks the most probable token: deterministic but can be repetitive.' : 'Sampling draws a token in proportion to its (filtered) probability.',
    output: vocab[chosen],
    codeLine: 5,
    activeComponents: ['select'],
    activeTokens: [chosen],
  });
  return t.steps;
}

/** Beam search over a next-token function. Scores are summed log-probabilities. */
export function beamSearch(
  next: (prefix: string[]) => Array<{ token: string; p: number }>,
  beamWidth: number,
  maxLen: number,
  eos = '</s>',
): Array<Array<{ tokens: string[]; logProb: number; done: boolean }>> {
  let beams = [{ tokens: [] as string[], logProb: 0, done: false }];
  const history = [beams];
  for (let step = 0; step < maxLen; step++) {
    const cand: typeof beams = [];
    for (const b of beams) {
      if (b.done) {
        cand.push(b);
        continue;
      }
      for (const { token, p } of next(b.tokens)) if (p > 0) cand.push({ tokens: [...b.tokens, token], logProb: b.logProb + Math.log(p), done: token === eos });
    }
    if (cand.length === 0) break;
    cand.sort((a, b) => b.logProb - a.logProb);
    beams = cand.slice(0, beamWidth);
    history.push(beams);
    if (beams.every((b) => b.done)) break;
  }
  return history;
}
