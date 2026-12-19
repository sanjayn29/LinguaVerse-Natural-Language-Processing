import { Suspense, lazy, useEffect, useMemo, useState } from 'react';
import { ModulePage } from '../../components/common/ModulePage';
import { ConceptTheater } from '../../components/concept-theater/ConceptTheater';
import { CodeStudio } from '../../components/code-editor/CodeStudio';
import { Badge, Button, Callout, Card, Select, Slider, SourceLabel, Stat, Tabs, TextArea, inputCls } from '../../components/common/ui';
import { Bar, Tex, TokenChip } from '../../components/common/viz';
import { Scatter2D } from '../../components/visualizations/Scatter2D';
import { SeriesChart } from '../../components/visualizations/Charts';
import { makeTracer, type TraceStep } from '../../types/trace';
import { trainWord2Vec, DEFAULT_W2V, modelToSpace, nearestNeighbors, vectorOf, analogy, project, type W2VModel, type W2VOptions } from '../../engines/embeddings';
import { basicTokens } from '../../engines/preprocessing';
import { cosine } from '../../utils/math';
import { LM_CORPUS } from '../../datasets';
import { usePublishFact } from '../shared';

const Scatter3D = lazy(() => import('../../components/visualizations/Scatter3D'));

/* ---------- Skip-gram training pair generation (real computation) ---------- */

interface PairState {
  tokens: string[];
  center: number;
  window: number;
  pairs: Array<[string, string]>;
}

function pairTrace(sentence: string, window: number, arch: 'skipgram' | 'cbow'): TraceStep<PairState>[] {
  const tokens = basicTokens(sentence);
  const t = makeTracer<PairState>();
  const all: Array<[string, string]> = [];
  t.push({ title: 'Sentence', current: { tokens, center: -1, window, pairs: [] }, explanation: `Word2Vec learns from (center, context) pairs taken from a sliding window of ±${window} words.`, codeLine: 1 });
  tokens.forEach((c, i) => {
    const ctx = tokens.filter((_, j) => j !== i && Math.abs(j - i) <= window);
    const newPairs: Array<[string, string]> = arch === 'skipgram' ? ctx.map((x) => [c, x]) : [[ctx.join(' + '), c]];
    all.push(...newPairs);
    t.push({
      title: `Center: ${c}`,
      current: { tokens, center: i, window, pairs: [...all] },
      explanation: arch === 'skipgram' ? `Skip-gram: predict each context word (${ctx.join(', ')}) from the center word "${c}". ${newPairs.length} new training pair(s).` : `CBOW: predict the center word "${c}" from the average of its context vectors (${ctx.join(', ')}).`,
      codeLine: arch === 'skipgram' ? 4 : 5,
      variables: { center: c, context: ctx.join(', '), totalPairs: all.length },
    });
  });
  t.push({ title: 'Train', current: { tokens, center: -1, window, pairs: all }, explanation: `${all.length} positive pairs. For each pair, SGD increases σ(w·c) for the true context and decreases it for ${DEFAULT_W2V.negative} random "negative" words. Words that share contexts end up with similar vectors.`, codeLine: 7 });
  return t.steps;
}

function PairView({ s }: { s: PairState }) {
  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap gap-1.5">
        {s.tokens.map((tok, i) => {
          const inWin = s.center >= 0 && i !== s.center && Math.abs(i - s.center) <= s.window;
          return (
            <TokenChip key={i} tone={i === s.center ? 'violet' : inWin ? 'cyan' : 'neutral'} active={i === s.center}>
              {tok}
            </TokenChip>
          );
        })}
      </div>
      <div className="flex flex-wrap gap-1 font-mono text-[11px]">
        {s.pairs.slice(-24).map((p, i) => (
          <span key={i} className="rounded border border-line bg-card2 px-1.5 py-0.5">
            ({p[0]} → {p[1]})
          </span>
        ))}
        {s.pairs.length > 24 && <span className="text-muted">… {s.pairs.length} total</span>}
      </div>
    </div>
  );
}

/* ---------- Shared trained model ---------- */

function useW2V(corpus: string, opts: W2VOptions) {
  const [model, setModel] = useState<W2VModel | null>(null);
  const [busy, setBusy] = useState(false);
  const [ms, setMs] = useState(0);
  const train = () => {
    setBusy(true);
    setTimeout(() => {
      const t0 = performance.now();
      const m = trainWord2Vec(corpus, opts);
      setMs(performance.now() - t0);
      setModel(m);
      setBusy(false);
    }, 20);
  };
  return { model, busy, ms, train };
}

function SpaceExperiment() {
  const [corpus, setCorpus] = useState(LM_CORPUS);
  const [opts, setOpts] = useState<W2VOptions>({ ...DEFAULT_W2V, removeStopWords: true });
  const { model, busy, ms, train } = useW2V(corpus, opts);
  const [dims, setDims] = useState<'2d' | '3d'>('2d');
  const [sel, setSel] = useState<string | null>('king');
  // train once on mount
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => train(), []);
  const space = model ? modelToSpace(model) : null;
  const proj2 = useMemo(() => (space ? project(space, 2) : null), [space]);
  const proj3 = useMemo(() => (space && dims === '3d' ? project(space, 3) : null), [space, dims]);
  const q = space && sel ? vectorOf(space, sel) : null;
  const nn = space && q ? nearestNeighbors(space, q, 6, [sel!]) : [];
  usePublishFact('similarity', sel && nn.length ? `In this Word2Vec model, the nearest neighbours of "${sel}" are ${nn.slice(0, 4).map((n) => `${n.word} (${n.similarity.toFixed(2)})`).join(', ')}. Words become similar when they appear in similar contexts in the training corpus, for example after "the" and before "rules".` : null);
  const set = (p: Partial<W2VOptions>) => setOpts((o) => ({ ...o, ...p }));
  return (
    <div className="grid gap-4 xl:grid-cols-[19rem_1fr]">
      <div className="flex flex-col gap-3">
        <Select<'skipgram' | 'cbow'> label="Architecture" value={opts.architecture} onChange={(v) => set({ architecture: v })} options={[{ value: 'skipgram', label: 'Skip-Gram' }, { value: 'cbow', label: 'CBOW' }]} />
        <Slider label="Embedding dimension" value={opts.dim} min={2} max={50} onChange={(v) => set({ dim: v })} />
        <Slider label="Context window" value={opts.window} min={1} max={5} onChange={(v) => set({ window: v })} />
        <Slider label="Negative samples" value={opts.negative} min={1} max={15} onChange={(v) => set({ negative: v })} />
        <Slider label="Epochs" value={opts.epochs} min={5} max={200} step={5} onChange={(v) => set({ epochs: v })} />
        <Slider label="Learning rate" value={opts.learningRate} min={0.005} max={0.2} step={0.005} onChange={(v) => set({ learningRate: v })} />
        <Slider label="Random seed" value={opts.seed} min={1} max={50} onChange={(v) => set({ seed: v })} />
        <TextArea value={corpus} onChange={setCorpus} rows={5} label="Training corpus" maxLength={20000} />
        <Button variant="primary" onClick={train} disabled={busy}>
          {busy ? 'Training…' : 'Train Word2Vec'}
        </Button>
      </div>
      <div className="flex flex-col gap-3">
        {model && space && proj2 ? (
          <>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <SourceLabel kind="computed">{space.source}</SourceLabel>
              <Tabs<'2d' | '3d'> size="sm" value={dims} onChange={setDims} tabs={[{ id: '2d', label: '2D (PCA)' }, { id: '3d', label: '3D (PCA, three.js)' }]} />
            </div>
            <div className="grid grid-cols-2 gap-2 md:grid-cols-4">
              <Stat label="Vocabulary" value={model.vocab.length} />
              <Stat label="Training pairs / epoch" value={model.pairsPerEpoch} tone="cyan" />
              <Stat label="Final loss" value={model.lossHistory.at(-1)?.toFixed(3) ?? '—'} tone="emerald" sub={`from ${model.lossHistory[0]?.toFixed(3)}`} />
              <Stat label="Training time" value={`${ms.toFixed(0)} ms`} tone="amber" />
            </div>
            {dims === '2d' ? (
              <Scatter2D points={proj2.points} labels={space.words} selected={sel} highlight={nn.map((n) => n.word)} onSelect={setSel} />
            ) : (
              <Suspense fallback={<div className="h-[420px] animate-pulse rounded-xl bg-card2" />}>{proj3 && <Scatter3D points={proj3.points} labels={space.words} selected={sel} highlight={nn.map((n) => n.word)} onSelect={setSel} />}</Suspense>
            )}
            <p className="text-xs text-muted">
              PCA keeps {((dims === '2d' ? proj2.explained : proj3?.explained ?? []).reduce((a, b) => a + b, 0) * 100).toFixed(0)}% of the variance. Distances in the projection only approximate the true {opts.dim}-dimensional distances, so always check the cosine values on the right. Click a word to select it.
            </p>
            <Card title={sel ? `Nearest neighbours of "${sel}" (cosine, full ${opts.dim}-d)` : 'Select a word'}>
              <div className="flex flex-col gap-1.5">
                {nn.map((n) => (
                  <Bar key={n.word} label={n.word} value={Math.max(0, n.similarity)} max={1} right={n.similarity.toFixed(3)} tone="cyan" />
                ))}
              </div>
              <select aria-label="Select word" className={`${inputCls} mt-2`} value={sel ?? ''} onChange={(e) => setSel(e.target.value)}>
                {space.words.map((w) => (
                  <option key={w}>{w}</option>
                ))}
              </select>
            </Card>
            <Card title="Training loss">
              <SeriesChart series={{ loss: model.lossHistory }} yLabel="avg loss" />
            </Card>
          </>
        ) : (
          <div className="h-80 animate-pulse rounded-xl bg-card2" />
        )}
      </div>
    </div>
  );
}

function AnalogyExperiment() {
  const { model, busy, train } = useW2V(LM_CORPUS, { ...DEFAULT_W2V, removeStopWords: true, epochs: 120, dim: 20 });
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => train(), []);
  const [a, setA] = useState('king');
  const [b, setB] = useState('man');
  const [c, setC] = useState('woman');
  const space = model ? modelToSpace(model) : null;
  const res = space ? analogy(space, a, b, c, 5) : null;
  const proj = useMemo(() => (space ? project(space, 2) : null), [space]);
  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-end gap-2">
        {[
          [a, setA],
          [b, setB],
          [c, setC],
        ].map(([v, s], i) => (
          <div key={i} className="flex items-center gap-2">
            <input className={`${inputCls} w-28`} value={v as string} onChange={(e) => (s as (x: string) => void)(e.target.value.toLowerCase())} aria-label={`analogy word ${i + 1}`} />
            <span className="font-mono text-lg">{i === 0 ? '−' : i === 1 ? '+' : '='}</span>
          </div>
        ))}
        <Badge tone="violet">{res?.result[0]?.word ?? '?'}</Badge>
        <Button size="sm" onClick={train} disabled={busy}>Retrain</Button>
      </div>
      <Tex tex={`\\vec{${a || 'a'}} - \\vec{${b || 'b'}} + \\vec{${c || 'c'}} \\approx\\ ?`} />
      {res && res.missing.length > 0 && <Callout kind="error">Not in the vocabulary: {res.missing.join(', ')}. Choose words from the training corpus.</Callout>}
      {res && res.result.length > 0 && (
        <Card title="Top candidates (input words excluded)">
          {res.result.map((r) => (
            <Bar key={r.word} label={r.word} value={Math.max(0, r.similarity)} max={1} right={r.similarity.toFixed(3)} tone="violet" />
          ))}
        </Card>
      )}
      {space && proj && <Scatter2D points={proj.points} labels={space.words} highlight={[a, b, c, res?.result[0]?.word ?? '']} lines={[[b, a], [c, res?.result[0]?.word ?? '']]} height={320} />}
      <Callout kind="warning" title="Honest result">
        This model is trained on about 170 words, so analogies are unreliable: try different seeds and you will see the answer change. The famous king − man + woman ≈ queen result came from vectors trained on about 100 billion words. That word2vec.c result also excluded the input words, just as this engine does.
      </Callout>
    </div>
  );
}

function ContextAnalysis() {
  const { model, train } = useW2V(LM_CORPUS, { ...DEFAULT_W2V, removeStopWords: true });
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => train(), []);
  const pairs: Array<[string, string]> = [['king', 'queen'], ['cat', 'dog'], ['paris', 'rome'], ['king', 'mouse'], ['student', 'milk'], ['language', 'model']];
  const space = model ? modelToSpace(model) : null;
  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <Card title="Similar contexts → similar vectors" subtitle="Cosine similarity between trained vectors">
        {space ? (
          <div className="flex flex-col gap-2">
            {pairs.map(([x, y]) => {
              const vx = vectorOf(space, x);
              const vy = vectorOf(space, y);
              const s = vx && vy ? cosine(vx, vy) : NaN;
              return <Bar key={x + y} label={`${x} ↔ ${y}`} value={Number.isFinite(s) ? Math.max(0, s) : 0} max={1} right={Number.isFinite(s) ? s.toFixed(3) : 'missing'} tone={s > 0.5 ? 'emerald' : 'amber'} />;
            })}
          </div>
        ) : (
          <div className="h-40 animate-pulse rounded-xl bg-card2" />
        )}
        <SourceLabel kind="computed" />
      </Card>
      <Card title="Why this happens">
        <p className="text-sm text-muted">
          In the corpus, "king" and "queen" both appear in "The ___ rules the kingdom". "cat" and "dog" share "sleeps on the mat" and "chases". Skip-gram pushes each word's vector towards the context vectors of its neighbours, so words with overlapping contexts move together. This is the <strong>distributional hypothesis</strong>: "you shall know a word by the company it keeps" (J.R. Firth, 1957).
        </p>
        <p className="mt-2 text-sm text-muted">One limitation: each word gets exactly one vector, so "bank" (river) and "bank" (money) share it. Contextual models such as BERT (Module 14) fix this.</p>
      </Card>
    </div>
  );
}

export default function Embeddings() {
  const theater = useMemo(() => pairTrace('the king rules the kingdom with the queen', 2, 'skipgram'), []);
  const cbow = useMemo(() => pairTrace('the cat sleeps on the mat', 2, 'cbow'), []);
  return (
    <ModulePage
      slug="embeddings"
      watch={<ConceptTheater title="Skip-Gram: generating training pairs" subtitle="Sliding a ±2 window over a sentence" trace={theater} render={(s) => <PairView s={s.current} />} badge={<SourceLabel kind="computed" />} />}
      experiments={[
        { id: 'space', title: 'Train & explore a vector space', description: 'Train Word2Vec in your browser and explore it in 2D/3D.', node: <SpaceExperiment /> },
        { id: 'analogy', title: 'Word analogies', description: 'Vector arithmetic: a − b + c.', node: <AnalogyExperiment /> },
      ]}
      code={
        <CodeStudio
          trace={cbow}
          render={(s) => <PairView s={s.current} />}
          code={{
            pseudocode: `for each sentence, for each position i:\n    center ← tokens[i]\n    context ← tokens[i−w .. i+w] \\ {center}\n    skip-gram: pairs += (center, c) for c in context\n    CBOW: pairs += (mean(context), center)\nfor epoch in 1..E:\n    for (w, c) in pairs:\n        g ← σ(W[w]·C[c]) − 1          # positive\n        for n in sample_negatives(k):  g_n ← σ(W[w]·C[n])\n        update W[w], C[c], C[n] by SGD`,
            python: `from gensim.models import Word2Vec\nfrom nltk import sent_tokenize, word_tokenize\n\ncorpus = open("corpus.txt").read()\nsentences = [word_tokenize(s.lower()) for s in sent_tokenize(corpus)]\nmodel = Word2Vec(sentences, vector_size=16, window=2, negative=5,\n                 sg=1, min_count=1, epochs=60, seed=7)\nprint(model.wv.most_similar("king", topn=5))\nprint(model.wv.most_similar(positive=["king", "woman"], negative=["man"]))`,
            formulas: [
              { label: 'Negative sampling loss', tex: '\\mathcal L = -\\log\\sigma(\\mathbf c_o^\\top\\mathbf w) - \\sum_{k=1}^{K}\\log\\sigma(-\\mathbf c_k^\\top\\mathbf w)' },
              { label: 'Noise distribution', tex: 'P_n(w) \\propto f(w)^{3/4}' },
              { label: 'Analogy (3CosAdd)', tex: 'd^* = \\arg\\max_{d\\notin\\{a,b,c\\}} \\cos(\\mathbf d, \\mathbf a - \\mathbf b + \\mathbf c)' },
            ],
            dependencies: 'gensim, nltk',
          }}
        />
      }
      analyze={<ContextAnalysis />}
    />
  );
}
