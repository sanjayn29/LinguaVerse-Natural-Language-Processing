import { useMemo, useState } from 'react';
import { ModulePage } from '../../components/common/ModulePage';
import { ConceptTheater } from '../../components/concept-theater/ConceptTheater';
import { CodeStudio } from '../../components/code-editor/CodeStudio';
import { Badge, Button, Callout, Card, Select, Slider, SourceLabel, Stat, cx } from '../../components/common/ui';
import { MatrixView, Tex, TokenChip } from '../../components/common/viz';
import { SeriesChart } from '../../components/visualizations/Charts';
import type { TraceStep } from '../../types/trace';
import { initRNN, rnnTrace, initLSTM, lstmStep, lstmManual, initGRU, gruStep, architectureParams, trainSequenceRNN, type RNNStepState } from '../../engines/sequence-models';
import { toyEmbeddings } from '../../engines/attention';
import { matvec, type Matrix, type Vector } from '../../utils/math';

const TOKENS = ['the', 'movie', 'was', 'not', 'good'];

function VecBar({ v, label }: { v: Vector; label: string }) {
  return (
    <div className="flex items-center gap-2">
      <span className="w-14 shrink-0 font-mono text-[11px] text-muted">{label}</span>
      <div className="flex gap-0.5">
        {v.map((x, i) => (
          <div key={i} title={x.toFixed(4)} className="flex h-7 w-7 items-center justify-center rounded font-mono text-[9px]" style={{ background: `color-mix(in srgb, var(${x >= 0 ? '--violet' : '--coral'}) ${Math.round(Math.min(1, Math.abs(x)) * 80)}%, var(--card2))` }}>
            {x.toFixed(1)}
          </div>
        ))}
      </div>
    </div>
  );
}

function RNNView({ s, tokens }: { s: RNNStepState; tokens: string[] }) {
  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center gap-1">
        {tokens.map((t, i) => (
          <div key={i} className="flex items-center gap-1">
            <div className={cx('flex flex-col items-center gap-1 rounded-xl border p-1.5 transition', i === s.t ? 'border-violet bg-violet/10' : i < s.t ? 'border-line bg-card2' : 'border-dashed border-line opacity-40')}>
              <span className="text-[10px] text-muted">h{i + 1}</span>
              <div className="flex gap-0.5">
                {(s.history[i] ?? []).map((x, k) => (
                  <span key={k} className="h-3 w-2 rounded-sm" style={{ background: `color-mix(in srgb, var(${x >= 0 ? '--violet' : '--coral'}) ${Math.round(Math.abs(x) * 90)}%, var(--card2))` }} />
                ))}
              </div>
              <TokenChip tone={i === s.t ? 'violet' : 'neutral'}>{t}</TokenChip>
            </div>
            {i < tokens.length - 1 && <span className={cx('text-lg', i < s.t ? 'text-violet' : 'text-muted')}>→</span>}
          </div>
        ))}
      </div>
      <div className="flex flex-col gap-1">
        <VecBar v={s.x} label="x_t" />
        <VecBar v={s.hPrev} label="h_{t−1}" />
        <VecBar v={s.Wx} label="W_xh x" />
        <VecBar v={s.Wh} label="W_hh h" />
        <VecBar v={s.pre} label="sum" />
        <VecBar v={s.h} label="h_t=tanh" />
      </div>
    </div>
  );
}

function RNNExperiment() {
  const [H, setH] = useState(4);
  const [seed, setSeed] = useState(3);
  const [i, setI] = useState(TOKENS.length - 1);
  const X = useMemo(() => toyEmbeddings(TOKENS, 4, 5), []);
  const w = useMemo(() => initRNN(4, H, 2, seed), [H, seed]);
  const trace = useMemo(() => rnnTrace(X, w, TOKENS), [X, w]);
  const step = trace[Math.min(i, trace.length - 1)];
  return (
    <div className="flex flex-col gap-3">
      <div className="grid gap-3 md:grid-cols-3">
        <Slider label="Hidden size" value={H} min={2} max={8} onChange={setH} />
        <Slider label="Weight seed" value={seed} min={1} max={50} onChange={setSeed} />
        <Slider label="Time step" value={i} min={0} max={TOKENS.length - 1} onChange={setI} format={(v) => `${v + 1}: ${TOKENS[v]}`} />
      </div>
      <SourceLabel kind="random-weights">input vectors are hash-seeded, not trained</SourceLabel>
      <RNNView s={step.current} tokens={TOKENS} />
      <div className="grid gap-3 md:grid-cols-2">
        <MatrixView data={w.Wxh} title="W_xh (H × D)" digits={2} cellSize="sm" />
        <MatrixView data={w.Whh} title="W_hh (H × H) — shared across time" digits={2} cellSize="sm" />
      </div>
    </div>
  );
}

function LSTMExperiment() {
  const [f, setF] = useState(0.9);
  const [ig, setIg] = useState(0.3);
  const [o, setO] = useState(0.8);
  const [cPrev, setCPrev] = useState(1.5);
  const [cand, setCand] = useState(-0.6);
  const r = lstmManual(cPrev, cand, f, ig, o);
  // memory decay demo: repeat the same forget gate for 20 steps
  const decay = Array.from({ length: 20 }, (_, t) => cPrev * f ** (t + 1));
  // real LSTM cell on a sequence for gate visualization
  const w = useMemo(() => initLSTM(4, 4, 9), []);
  const X = useMemo(() => toyEmbeddings(TOKENS, 4, 5), []);
  const steps = useMemo(() => {
    let h = new Array(4).fill(0);
    let c = new Array(4).fill(0);
    return X.map((x) => {
      const g = lstmStep(x, h, c, w);
      h = g.h;
      c = g.c;
      return g;
    });
  }, [X, w]);
  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <Card title="Control the gates by hand" subtitle="One memory cell (scalar)">
        <div className="flex flex-col gap-2">
          <Slider label="Previous cell state c_{t−1}" value={cPrev} min={-3} max={3} step={0.1} onChange={setCPrev} />
          <Slider label="Candidate g_t = tanh(…)" value={cand} min={-1} max={1} step={0.05} onChange={setCand} />
          <Slider label="Forget gate f_t" value={f} min={0} max={1} step={0.01} onChange={setF} />
          <Slider label="Input gate i_t" value={ig} min={0} max={1} step={0.01} onChange={setIg} />
          <Slider label="Output gate o_t" value={o} min={0} max={1} step={0.01} onChange={setO} />
        </div>
        <Tex block tex={`c_t = ${f.toFixed(2)}\\cdot${cPrev.toFixed(2)} + ${ig.toFixed(2)}\\cdot${cand.toFixed(2)} = ${r.c.toFixed(3)}`} />
        <Tex block tex={`h_t = ${o.toFixed(2)}\\cdot\\tanh(${r.c.toFixed(3)}) = ${r.h.toFixed(3)}`} />
        <div className="mt-2 text-xs text-muted">If the same forget gate repeats for 20 steps, the memory decays like this:</div>
        <SeriesChart series={{ 'c_t': decay }} xLabel="steps" height={150} />
        <p className="text-xs text-muted">With f = 1 and i = 0, the cell state is copied unchanged. This additive "conveyor belt" is how LSTMs carry information (and gradients) across long distances.</p>
      </Card>
      <Card title="Real LSTM gate activations" subtitle="Random weights, 4 hidden units">
        <SourceLabel kind="random-weights" />
        {(['f', 'i', 'o', 'c', 'h'] as const).map((k) => (
          <div key={k} className="mt-2">
            <div className="text-xs font-semibold text-muted">{{ f: 'forget gate', i: 'input gate', o: 'output gate', c: 'cell state', h: 'hidden state' }[k]}</div>
            <MatrixView data={steps.map((s) => s[k])} rowLabels={TOKENS} digits={2} cellSize="sm" positiveOnly={k !== 'c' && k !== 'h'} />
          </div>
        ))}
      </Card>
    </div>
  );
}

function GRUExperiment() {
  const w = useMemo(() => initGRU(4, 4, 4), []);
  const X = useMemo(() => toyEmbeddings(TOKENS, 4, 5), []);
  const steps = useMemo(() => {
    let h = new Array(4).fill(0);
    return X.map((x) => {
      const g = gruStep(x, h, w);
      h = g.h;
      return g;
    });
  }, [X, w]);
  const [D, setD] = useState(100);
  const [Hh, setHh] = useState(128);
  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <Card title="GRU gates over the sequence">
        <SourceLabel kind="random-weights" />
        {(['z', 'r', 'h'] as const).map((k) => (
          <div key={k} className="mt-2">
            <div className="text-xs font-semibold text-muted">{{ z: 'update gate z', r: 'reset gate r', h: 'hidden state h' }[k]}</div>
            <MatrixView data={steps.map((s) => s[k])} rowLabels={TOKENS} digits={2} cellSize="sm" positiveOnly={k !== 'h'} />
          </div>
        ))}
        <p className="mt-2 text-xs text-muted">This uses Cho et al.'s convention h = (1−z)·h_prev + z·h̃. PyTorch uses the mirrored form, so z means the opposite there.</p>
      </Card>
      <Card title="Parameter count comparison">
        <Slider label="Input size D" value={D} min={10} max={1000} step={10} onChange={setD} />
        <Slider label="Hidden size H" value={Hh} min={8} max={1024} step={8} onChange={setHh} />
        <div className="mt-3 grid grid-cols-3 gap-2">
          {(['rnn', 'gru', 'lstm'] as const).map((t) => (
            <Stat key={t} label={t.toUpperCase()} value={architectureParams(t, D, Hh).toLocaleString()} tone={t === 'rnn' ? 'violet' : t === 'gru' ? 'cyan' : 'emerald'} sub={`${t === 'rnn' ? 1 : t === 'gru' ? 3 : 4}× (H(D+H)+H)`} />
          ))}
        </div>
        <p className="mt-2 text-xs text-muted">Per layer, excluding the output layer. PyTorch's LSTM stores two bias vectors per gate, so it reports 4H more parameters.</p>
      </Card>
    </div>
  );
}

function TrainingExperiment() {
  const [kind, setKind] = useState<'sine' | 'sawtooth' | 'square'>('sine');
  const [hidden, setHidden] = useState(8);
  const [epochs, setEpochs] = useState(150);
  const [lr, setLr] = useState(0.05);
  const [seed, setSeed] = useState(1);
  const [res, setRes] = useState<ReturnType<typeof trainSequenceRNN> | null>(null);
  const [busy, setBusy] = useState(false);
  const series = useMemo(() => Array.from({ length: 30 }, (_, t) => (kind === 'sine' ? Math.sin(t / 2.5) : kind === 'sawtooth' ? ((t % 6) / 3 - 1) : t % 8 < 4 ? 0.8 : -0.8)), [kind]);
  const train = () => {
    setBusy(true);
    setTimeout(() => {
      setRes(trainSequenceRNN(series, hidden, epochs, lr, seed));
      setBusy(false);
    }, 20);
  };
  return (
    <div className="grid gap-4 xl:grid-cols-[18rem_1fr]">
      <div className="flex flex-col gap-3">
        <Select<'sine' | 'sawtooth' | 'square'> label="Sequence" value={kind} onChange={setKind} options={[{ value: 'sine', label: 'Sine wave' }, { value: 'sawtooth', label: 'Sawtooth' }, { value: 'square', label: 'Square wave' }]} />
        <Slider label="Hidden units" value={hidden} min={2} max={24} onChange={setHidden} />
        <Slider label="Epochs" value={epochs} min={10} max={600} step={10} onChange={setEpochs} />
        <Slider label="Learning rate" value={lr} min={0.001} max={0.3} step={0.001} onChange={setLr} />
        <Slider label="Seed" value={seed} min={1} max={50} onChange={setSeed} />
        <Button variant="primary" onClick={train} disabled={busy}>{busy ? 'Training…' : 'Train with BPTT'}</Button>
      </div>
      <div className="flex flex-col gap-3">
        {res ? (
          <>
            <SourceLabel kind="computed">full BPTT, gradient clipping at norm 5</SourceLabel>
            <div className="grid grid-cols-2 gap-2">
              <Stat label="Initial MSE" value={res.lossHistory[0].toFixed(4)} tone="coral" />
              <Stat label="Final MSE" value={res.lossHistory.at(-1)!.toFixed(4)} tone="emerald" />
            </div>
            <Card title="Loss per epoch"><SeriesChart series={{ MSE: res.lossHistory }} /></Card>
            <Card title="Next-value prediction (training sequence)"><SeriesChart series={{ target: res.targets, prediction: res.predictions }} xLabel="t" /></Card>
            <p className="text-xs text-muted">The network is evaluated on the same sequence it was trained on, so this shows fitting, not generalization. Try a learning rate above 0.2 to see training become unstable.</p>
          </>
        ) : (
          <Callout kind="info">Press <strong>Train with BPTT</strong> to train a real recurrent network in your browser to predict the next value of the sequence.</Callout>
        )}
      </div>
    </div>
  );
}

/** ‖∂h_T/∂h_t‖ computed exactly via Jacobian products J_k = diag(1 − h_k²)·W_hh. */
function gradientNorms(Whh: Matrix, hs: Vector[]): number[] {
  const H = Whh.length;
  let J: Matrix = Array.from({ length: H }, (_, i) => Array.from({ length: H }, (_, j) => (i === j ? 1 : 0)));
  const norms: number[] = [];
  for (let k = hs.length - 1; k >= 0; k--) {
    norms.unshift(Math.sqrt(J.flat().reduce((a, x) => a + x * x, 0)));
    const d = hs[k].map((h) => 1 - h * h);
    const Jk = Whh.map((row, i) => row.map((x) => d[i] * x));
    J = J.map((row) => Jk[0].map((_, j) => row.reduce((a, x, m) => a + x * Jk[m][j], 0)));
  }
  return norms;
}

function VanishingAnalysis() {
  const [scale, setScale] = useState(0.6);
  const T = 25;
  const H = 6;
  const data = useMemo(() => {
    const base = initRNN(H, H, 1, 2);
    const Whh = base.Whh.map((r) => r.map((x) => (x * scale) / 0.4));
    const w = { ...base, Whh };
    const xs = Array.from({ length: T }, (_, t) => Array.from({ length: H }, (_, k) => Math.sin(t + k) * 0.5));
    const tr = rnnTrace(xs, w);
    return gradientNorms(Whh, tr.map((s) => s.current.h));
  }, [scale]);
  const ratio = data[0] / data[data.length - 1];
  return (
    <Card title="Vanishing and exploding gradients, measured" subtitle={`‖∂h_${T}/∂h_t‖ for a ${H}-unit tanh RNN over ${T} steps`}>
      <Slider label="Recurrent weight scale" value={scale} min={0.1} max={2} step={0.05} onChange={setScale} />
      <SeriesChart series={{ 'gradient norm': data }} xLabel="time step t" height={220} />
      <div className="grid grid-cols-2 gap-2">
        <Stat label="Norm at t = 1" value={data[0].toExponential(2)} tone={ratio < 1e-3 ? 'coral' : ratio > 1e3 ? 'amber' : 'emerald'} />
        <Stat label="Ratio t=1 / t=T" value={ratio.toExponential(2)} tone="cyan" />
      </div>
      <Tex block tex="\frac{\partial h_T}{\partial h_t} = \prod_{k=t+1}^{T} \operatorname{diag}(1-h_k^2)\,W_{hh}" />
      <p className="text-sm text-muted">Each step multiplies the gradient by a Jacobian. If its norm is usually below 1, the gradient shrinks exponentially and early words stop influencing learning. If it is above 1, the gradient can explode, which is why training clips gradients. The norms here are computed exactly from the forward pass. <Badge>computed</Badge></p>
    </Card>
  );
}

export default function SequenceModels() {
  const X = useMemo(() => toyEmbeddings(TOKENS, 4, 5), []);
  const w = useMemo(() => initRNN(4, 4, 2, 3), []);
  const trace = useMemo(() => rnnTrace(X, w, TOKENS), [X, w]);
  const render = (s: TraceStep<RNNStepState>) => <RNNView s={s.current} tokens={TOKENS} />;
  return (
    <ModulePage
      slug="sequence-models"
      watch={<ConceptTheater title="An RNN reads a sentence" subtitle="One word at a time, carrying a hidden state" trace={trace} render={render} badge={<SourceLabel kind="random-weights" />} />}
      experiments={[
        { id: 'rnn', title: 'RNN cell inspector', description: 'Every vector in the recurrence.', node: <RNNExperiment /> },
        { id: 'lstm', title: 'LSTM gates', description: 'Control forget/input/output gates by hand.', node: <LSTMExperiment /> },
        { id: 'gru', title: 'GRU & parameter counts', description: 'Fewer gates, fewer parameters.', node: <GRUExperiment /> },
        { id: 'bptt', title: 'Train an RNN (BPTT)', description: 'Real training in the browser.', node: <TrainingExperiment /> },
      ]}
      code={
        <CodeStudio
          trace={trace}
          render={render}
          code={{
            pseudocode: `h ← zeros(H)\nfor t in 1..T:\n    h ← tanh(W_xh · x_t + W_hh · h + b_h)\n    y_t ← W_hy · h + b_y\nreturn ys, h`,
            python: `import numpy as np\n\nrng = np.random.default_rng(3)\nD, H = 4, 4\nWxh = rng.normal(0, 0.5, (H, D)); Whh = rng.normal(0, 0.4, (H, H)); bh = np.zeros(H)\n\ndef rnn_forward(X):\n    h = np.zeros(H)\n    states = []\n    for x in X:\n        h = np.tanh(Wxh @ x + Whh @ h + bh)\n        states.append(h)\n    return np.array(states)\n\nX = rng.normal(size=(5, D))\nprint(rnn_forward(X).round(3))\n# In PyTorch: torch.nn.RNN(D, H), torch.nn.LSTM(D, H), torch.nn.GRU(D, H)`,
            formulas: [
              { label: 'RNN', tex: 'h_t = \\tanh(W_{xh}x_t + W_{hh}h_{t-1} + b_h)' },
              { label: 'LSTM cell', tex: 'c_t = f_t\\odot c_{t-1} + i_t\\odot g_t,\\quad h_t = o_t\\odot\\tanh(c_t)' },
              { label: 'GRU', tex: 'h_t = (1-z_t)\\odot h_{t-1} + z_t\\odot\\tilde h_t' },
            ],
            dependencies: 'numpy',
          }}
        />
      }
      analyze={<VanishingAnalysis />}
    />
  );
}

export { matvec };
