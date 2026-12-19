import { makeTracer, type Trace } from '../../types/trace';
import { matvec, sigmoid, type Matrix, type Vector } from '../../utils/math';
import { createRng, randomMatrix } from '../../utils/random';

const addV = (...vs: Vector[]) => vs[0].map((_, i) => vs.reduce((s, v) => s + v[i], 0));
const mulV = (a: Vector, b: Vector) => a.map((x, i) => x * b[i]);
const tanhV = (v: Vector) => v.map(Math.tanh);
const sigV = (v: Vector) => v.map(sigmoid);

export interface RNNWeights {
  Wxh: Matrix; // H × D
  Whh: Matrix; // H × H
  bh: Vector;
  Why: Matrix; // O × H
  by: Vector;
}

export function initRNN(D: number, H: number, O: number, seed: number): RNNWeights {
  const rng = createRng(seed);
  return { Wxh: randomMatrix(H, D, rng, 0.5), Whh: randomMatrix(H, H, rng, 0.4), bh: new Array(H).fill(0), Why: randomMatrix(O, H, rng, 0.5), by: new Array(O).fill(0) };
}

export interface RNNStepState {
  t: number;
  x: Vector;
  hPrev: Vector;
  Wx: Vector;
  Wh: Vector;
  pre: Vector;
  h: Vector;
  y: Vector;
  history: Vector[];
}

/** Elman RNN: h_t = tanh(W_xh x_t + W_hh h_{t−1} + b_h), y_t = W_hy h_t + b_y */
export function rnnTrace(inputs: Vector[], w: RNNWeights, tokens?: string[]): Trace<RNNStepState> {
  const t = makeTracer<RNNStepState>();
  let h = new Array(w.Whh.length).fill(0);
  const history: Vector[] = [];
  inputs.forEach((x, i) => {
    const Wx = matvec(w.Wxh, x);
    const Wh = matvec(w.Whh, h);
    const pre = addV(Wx, Wh, w.bh);
    const hNew = tanhV(pre);
    const y = addV(matvec(w.Why, hNew), w.by);
    history.push(hNew);
    t.push({
      title: `t = ${i + 1}${tokens?.[i] ? ` (“${tokens[i]}”)` : ''}`,
      previous: undefined,
      current: { t: i, x, hPrev: h, Wx, Wh, pre, h: hNew, y, history: history.slice() },
      operation: 'h_t = tanh(W_xh·x_t + W_hh·h_{t−1} + b_h)',
      explanation: `The same weights are reused at every time step. The new hidden state mixes the current input with a summary of everything seen so far (h_{t−1}).`,
      codeLine: 3,
      activeTokens: [i],
      variables: { 'x_t': x.map((v) => +v.toFixed(3)), 'h_{t-1}': h.map((v) => +v.toFixed(3)), 'h_t': hNew.map((v) => +v.toFixed(3)) },
    });
    h = hNew;
  });
  return t.steps;
}

export interface LSTMGates {
  f: Vector;
  i: Vector;
  g: Vector; // candidate
  o: Vector;
  c: Vector;
  h: Vector;
  cPrev: Vector;
  hPrev: Vector;
}

export interface LSTMWeights {
  Wf: Matrix; Wi: Matrix; Wg: Matrix; Wo: Matrix; // H × (H + D) acting on [h_{t-1}; x_t]
  bf: Vector; bi: Vector; bg: Vector; bo: Vector;
}

export function initLSTM(D: number, H: number, seed: number): LSTMWeights {
  const rng = createRng(seed);
  const m = () => randomMatrix(H, H + D, rng, 0.5);
  return { Wf: m(), Wi: m(), Wg: m(), Wo: m(), bf: new Array(H).fill(1), bi: new Array(H).fill(0), bg: new Array(H).fill(0), bo: new Array(H).fill(0) };
}

/** Standard LSTM cell (forget-gate bias initialized to 1, a common practice). */
export function lstmStep(x: Vector, hPrev: Vector, cPrev: Vector, w: LSTMWeights): LSTMGates {
  const z = [...hPrev, ...x];
  const f = sigV(addV(matvec(w.Wf, z), w.bf));
  const i = sigV(addV(matvec(w.Wi, z), w.bi));
  const g = tanhV(addV(matvec(w.Wg, z), w.bg));
  const o = sigV(addV(matvec(w.Wo, z), w.bo));
  const c = addV(mulV(f, cPrev), mulV(i, g));
  const h = mulV(o, tanhV(c));
  return { f, i, g, o, c, h, cPrev, hPrev };
}

/** LSTM cell with manually overridden (scalar) gate values — for the interactive slider demo. */
export function lstmManual(cPrev: number, candidate: number, f: number, i: number, o: number) {
  const c = f * cPrev + i * candidate;
  return { c, h: o * Math.tanh(c) };
}

export interface GRUWeights {
  Wz: Matrix; Wr: Matrix; Wh: Matrix; // H × (H + D)
  bz: Vector; br: Vector; bh: Vector;
}

export function initGRU(D: number, H: number, seed: number): GRUWeights {
  const rng = createRng(seed);
  const m = () => randomMatrix(H, H + D, rng, 0.5);
  return { Wz: m(), Wr: m(), Wh: m(), bz: new Array(H).fill(0), br: new Array(H).fill(0), bh: new Array(H).fill(0) };
}

/** GRU (Cho et al., 2014): h_t = (1 − z) ⊙ h_{t−1} + z ⊙ h̃ (PyTorch uses the mirrored convention z ⊙ h_{t−1} + (1−z) ⊙ h̃). */
export function gruStep(x: Vector, hPrev: Vector, w: GRUWeights) {
  const zIn = [...hPrev, ...x];
  const z = sigV(addV(matvec(w.Wz, zIn), w.bz));
  const r = sigV(addV(matvec(w.Wr, zIn), w.br));
  const hTilde = tanhV(addV(matvec(w.Wh, [...mulV(r, hPrev), ...x]), w.bh));
  const h = hPrev.map((hp, k) => (1 - z[k]) * hp + z[k] * hTilde[k]);
  return { z, r, hTilde, h, hPrev };
}

export function architectureParams(type: 'rnn' | 'lstm' | 'gru', D: number, H: number): number {
  const perGate = H * (D + H) + H;
  return type === 'rnn' ? perGate : type === 'lstm' ? 4 * perGate : 3 * perGate;
}

/* ---------------- Tiny trainable RNN (BPTT) for sequence prediction ---------------- */

export interface SeqTrainResult {
  lossHistory: number[];
  predictions: number[];
  targets: number[];
  weights: RNNWeights;
}

/**
 * Trains a scalar-input, scalar-output Elman RNN with full backpropagation through time
 * to predict x_{t+1} from x_1..x_t. Gradients are clipped (global norm 5) to avoid explosion.
 */
export function trainSequenceRNN(series: number[], hidden: number, epochs: number, lr: number, seed: number, onEpoch?: (e: number, loss: number) => void): SeqTrainResult {
  if (series.length < 3) throw new Error('Need at least 3 points');
  const w = initRNN(1, hidden, 1, seed);
  const xs = series.slice(0, -1);
  const ys = series.slice(1);
  const T = xs.length;
  const lossHistory: number[] = [];
  const forward = () => {
    const hs: Vector[] = [new Array(hidden).fill(0)];
    const outs: number[] = [];
    for (let t = 0; t < T; t++) {
      const h = tanhV(addV(matvec(w.Wxh, [xs[t]]), matvec(w.Whh, hs[t]), w.bh));
      hs.push(h);
      outs.push(matvec(w.Why, h)[0] + w.by[0]);
    }
    return { hs, outs };
  };
  for (let e = 0; e < epochs; e++) {
    const { hs, outs } = forward();
    let loss = 0;
    const dWxh = w.Wxh.map((r) => r.map(() => 0));
    const dWhh = w.Whh.map((r) => r.map(() => 0));
    const dbh = new Array(hidden).fill(0);
    const dWhy = w.Why.map((r) => r.map(() => 0));
    let dby = 0;
    let dhNext = new Array(hidden).fill(0);
    for (let t = T - 1; t >= 0; t--) {
      const err = outs[t] - ys[t];
      loss += (err * err) / T;
      const dy = (2 * err) / T;
      dby += dy;
      for (let j = 0; j < hidden; j++) dWhy[0][j] += dy * hs[t + 1][j];
      const dh = dhNext.map((v, j) => v + dy * w.Why[0][j]);
      const dpre = dh.map((v, j) => v * (1 - hs[t + 1][j] ** 2));
      const dhPrev = new Array(hidden).fill(0);
      for (let j = 0; j < hidden; j++) {
        dbh[j] += dpre[j];
        dWxh[j][0] += dpre[j] * xs[t];
        for (let k = 0; k < hidden; k++) {
          dWhh[j][k] += dpre[j] * hs[t][k];
          dhPrev[k] += dpre[j] * w.Whh[j][k];
        }
      }
      dhNext = dhPrev;
    }
    const all = [...dWxh.flat(), ...dWhh.flat(), ...dbh, ...dWhy.flat(), dby];
    const gnorm = Math.sqrt(all.reduce((s, g) => s + g * g, 0));
    const clip = gnorm > 5 ? 5 / gnorm : 1;
    for (let j = 0; j < hidden; j++) {
      w.Wxh[j][0] -= lr * clip * dWxh[j][0];
      w.bh[j] -= lr * clip * dbh[j];
      w.Why[0][j] -= lr * clip * dWhy[0][j];
      for (let k = 0; k < hidden; k++) w.Whh[j][k] -= lr * clip * dWhh[j][k];
    }
    w.by[0] -= lr * clip * dby;
    lossHistory.push(loss);
    onEpoch?.(e, loss);
  }
  return { lossHistory, predictions: forward().outs, targets: ys, weights: w };
}
