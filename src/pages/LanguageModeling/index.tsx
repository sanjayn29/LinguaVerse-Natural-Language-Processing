import { useMemo, useState } from 'react';
import { ModulePage } from '../../components/common/ModulePage';
import { ConceptTheater } from '../../components/concept-theater/ConceptTheater';
import { CodeStudio } from '../../components/code-editor/CodeStudio';
import { Badge, Button, Callout, Card, Select, Slider, SourceLabel, Stat, TextArea, inputCls, cx } from '../../components/common/ui';
import { Bar, Tex, TokenChip } from '../../components/common/viz';
import type { TraceStep } from '../../types/trace';
import { NGramModel, ngramCountTrace, BOS, EOS, type NGramTableState, type Smoothing } from '../../engines/language-modeling';
import { LM_CORPUS, LM_EVAL_CORPUS } from '../../datasets';
import { useDebounced } from '../shared';

type GenState = { tokens: string[]; candidates: Array<{ word: string; p: number }>; chosen?: string };

function CountView({ s }: { s: NGramTableState }) {
  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap gap-1">
        {s.sentence.map((w, i) => {
          const inGram = i <= s.position && i > s.position - s.ngram.length;
          return (
            <TokenChip key={i} tone={inGram ? 'violet' : w === BOS || w === EOS ? 'amber' : 'neutral'} active={i === s.position}>
              {w}
            </TokenChip>
          );
        })}
      </div>
      <div className="max-h-56 overflow-auto rounded-lg border border-line">
        <table className="w-full text-sm">
          <thead className="sticky top-0 bg-card2 text-left text-xs text-muted">
            <tr>
              <th className="p-1.5">n-gram</th>
              <th className="p-1.5 text-right">count</th>
            </tr>
          </thead>
          <tbody>
            {s.counts.map((c) => (
              <tr key={c.ngram} className={cx('border-t border-line', c.ngram === s.ngram.join(' ') && 'bg-violet/15')}>
                <td className="p-1.5 font-mono">{c.ngram}</td>
                <td className="p-1.5 text-right font-mono">{c.count}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function GenView({ s }: { s: GenState }) {
  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap gap-1">
        {s.tokens.map((t, i) => (
          <TokenChip key={i} tone={i === s.tokens.length - 1 && s.chosen ? 'violet' : t === BOS ? 'amber' : 'neutral'}>
            {t}
          </TokenChip>
        ))}
      </div>
      <div className="flex flex-col gap-1">
        {s.candidates.slice(0, 8).map((c) => (
          <Bar key={c.word} label={c.word} value={c.p} max={Math.max(...s.candidates.map((x) => x.p))} right={c.p.toFixed(3)} tone={c.word === s.chosen ? 'emerald' : 'violet'} />
        ))}
      </div>
    </div>
  );
}

function useModel(corpus: string, order: number, smoothing: Smoothing, k: number) {
  return useMemo(() => new NGramModel({ order, smoothing, k }).fit(corpus), [corpus, order, smoothing, k]);
}

function PredictExperiment() {
  const [corpus, setCorpus] = useState(LM_CORPUS);
  const [order, setOrder] = useState(2);
  const [smoothing, setSmoothing] = useState<Smoothing>('none');
  const [k, setK] = useState(0.5);
  const [prompt, setPrompt] = useState('the king');
  const deb = useDebounced(corpus, 400);
  const model = useModel(deb, order, smoothing, k);
  const words = prompt.toLowerCase().split(/\s+/).filter(Boolean);
  const ctx = [...Array(Math.max(0, order - 1 - words.length)).fill(BOS), ...words].slice(-(order - 1) || words.length);
  const dist = useMemo(() => model.nextDistribution(order > 1 ? ctx : []), [model, order, ctx.join(' ')]); // eslint-disable-line react-hooks/exhaustive-deps
  const top = dist.slice(0, 10);
  const nonzero = dist.filter((d) => d.p > 0).length;
  return (
    <div className="grid gap-4 xl:grid-cols-[19rem_1fr]">
      <div className="flex flex-col gap-3">
        <Select<number> label="Model order" value={order} onChange={setOrder} options={[1, 2, 3, 4].map((n) => ({ value: n, label: ['Unigram', 'Bigram', 'Trigram', '4-gram'][n - 1] }))} />
        <Select<Smoothing> label="Smoothing" value={smoothing} onChange={setSmoothing} options={[{ value: 'none', label: 'None (MLE)' }, { value: 'laplace', label: 'Laplace (add-1)' }, { value: 'add-k', label: 'Add-k' }]} />
        {smoothing === 'add-k' && <Slider label="k" value={k} min={0.01} max={2} step={0.01} onChange={setK} />}
        <TextArea value={corpus} onChange={setCorpus} rows={6} label="Training corpus" maxLength={20000} />
      </div>
      <div className="flex flex-col gap-3">
        <label className="text-sm font-medium text-muted" htmlFor="lm-prompt">Context (prompt)</label>
        <input id="lm-prompt" className={inputCls} value={prompt} onChange={(e) => setPrompt(e.target.value)} />
        <div className="flex flex-wrap gap-2">
          <SourceLabel kind="computed" />
          <Badge tone="cyan">Model sees: [{order > 1 ? ctx.join(' ') : '(no context)'}]</Badge>
          <Badge>Vocabulary |V| = {model.vocab.length}</Badge>
          <Badge tone={nonzero ? 'emerald' : 'coral'}>{nonzero} word(s) with p &gt; 0</Badge>
        </div>
        {top.length && top[0].p > 0 ? (
          <Card title="Next-word distribution">
            {top.map((d) => (
              <div key={d.word} className="mb-1.5">
                <Bar label={d.word} value={d.p} max={top[0].p} right={d.p.toFixed(4)} tone="violet" />
                <div className="pl-1 font-mono text-[11px] text-muted">{d.formula}</div>
              </div>
            ))}
          </Card>
        ) : (
          <Callout kind="warning" title="Unseen context">
            The context "{ctx.join(' ')}" never occurs in the corpus, so the MLE distribution is undefined (all counts are zero). Smoothing spreads a little probability over all words; backoff to a shorter context is another fix used by real systems.
          </Callout>
        )}
      </div>
    </div>
  );
}

function GenerateExperiment() {
  const [order, setOrder] = useState(3);
  const [seed, setSeed] = useState(1);
  const [strategy, setStrategy] = useState<'sample' | 'greedy'>('sample');
  const [prompt, setPrompt] = useState('the');
  const [len, setLen] = useState(12);
  const model = useModel(LM_CORPUS, order, 'none', 1);
  const trace = useMemo(() => model.generate(prompt, len, seed, strategy), [model, prompt, len, seed, strategy]);
  const final = trace[trace.length - 1]?.current;
  return (
    <div className="flex flex-col gap-3">
      <div className="grid gap-3 md:grid-cols-5">
        <Select<number> label="Order" value={order} onChange={setOrder} options={[1, 2, 3, 4].map((n) => ({ value: n, label: `${n}-gram` }))} />
        <Select<'sample' | 'greedy'> label="Decoding" value={strategy} onChange={setStrategy} options={[{ value: 'sample', label: 'Random sampling' }, { value: 'greedy', label: 'Greedy (argmax)' }]} />
        <Slider label="Seed" value={seed} min={1} max={100} onChange={setSeed} />
        <Slider label="Max tokens" value={len} min={3} max={40} onChange={setLen} />
        <div className="flex flex-col gap-1 text-sm">
          <label htmlFor="gen-prompt" className="font-medium text-muted">Prompt</label>
          <input id="gen-prompt" className={inputCls} value={prompt} onChange={(e) => setPrompt(e.target.value)} />
        </div>
      </div>
      <Card title="Generated text">
        <p className="font-display text-lg">{final?.tokens.filter((t) => t !== BOS && t !== EOS).join(' ')}</p>
        <div className="mt-2 flex gap-2">
          <Button size="sm" onClick={() => setSeed((s) => s + 1)}>Sample again</Button>
          <SourceLabel kind="computed" />
        </div>
      </Card>
      <Callout kind="info">Higher orders copy longer chunks of the training corpus verbatim (it has only {LM_CORPUS.split(/\s+/).length} words). A unigram model produces word salad. Greedy decoding always returns the same text and often loops.</Callout>
    </div>
  );
}

function PerplexityAnalysis() {
  const [evalText, setEvalText] = useState(LM_EVAL_CORPUS);
  const deb = useDebounced(evalText, 400);
  const configs: Array<{ order: number; smoothing: Smoothing; k?: number }> = [
    { order: 1, smoothing: 'laplace' },
    { order: 2, smoothing: 'none' },
    { order: 2, smoothing: 'laplace' },
    { order: 2, smoothing: 'add-k', k: 0.1 },
    { order: 3, smoothing: 'none' },
    { order: 3, smoothing: 'laplace' },
    { order: 3, smoothing: 'add-k', k: 0.1 },
  ];
  const rows = useMemo(
    () =>
      configs.map((c) => {
        const m = new NGramModel({ order: c.order, smoothing: c.smoothing, k: c.k }).fit(LM_CORPUS);
        return { ...c, ...m.perplexity(deb) };
      }),
    [deb], // eslint-disable-line react-hooks/exhaustive-deps
  );
  const finite = rows.filter((r) => Number.isFinite(r.perplexity));
  const best = finite.length ? finite.reduce((a, b) => (a.perplexity < b.perplexity ? a : b)) : null;
  return (
    <div className="flex flex-col gap-4">
      <TextArea value={evalText} onChange={setEvalText} rows={2} label="Held-out evaluation text (not used for training)" maxLength={3000} />
      <div className="overflow-auto">
        <table className="w-full min-w-[34rem] text-sm">
          <thead className="text-left text-xs text-muted">
            <tr>
              <th className="p-2">Model</th>
              <th className="p-2">Smoothing</th>
              <th className="p-2 text-right">Perplexity</th>
              <th className="p-2 text-right">Tokens N</th>
              <th className="p-2">Zero-probability tokens</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i} className={cx('border-t border-line', best === r && 'bg-emerald/10')}>
                <td className="p-2">{r.order}-gram</td>
                <td className="p-2">{r.smoothing}{r.k ? ` (k=${r.k})` : ''}</td>
                <td className="p-2 text-right font-mono">{Number.isFinite(r.perplexity) ? r.perplexity.toFixed(2) : '∞'}</td>
                <td className="p-2 text-right font-mono">{r.N}</td>
                <td className="p-2 text-xs text-muted">{r.zeroProbTokens.length ? r.zeroProbTokens.slice(0, 5).join(', ') : '—'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="grid gap-3 md:grid-cols-3">
        <Stat label="Best model" value={best ? `${best.order}-gram ${best.smoothing}` : '—'} tone="emerald" sub={best ? `PP = ${best.perplexity.toFixed(2)}` : 'all infinite'} />
        <Stat label="Unsmoothed models" value={rows.filter((r) => r.smoothing === 'none' && !Number.isFinite(r.perplexity)).length} tone="coral" sub="with infinite perplexity" />
        <Stat label="Training words" value={LM_CORPUS.split(/\s+/).length} tone="cyan" />
      </div>
      <Tex block tex={'PP(W) = \\exp\\Big(-\\frac{1}{N}\\sum_{i=1}^{N}\\log P(w_i \\mid w_{i-n+1}^{i-1})\\Big)'} />
      <p className="text-sm text-muted">Perplexity is the "effective branching factor": lower is better. A single unseen n-gram gives an unsmoothed model probability 0, so perplexity becomes infinite. Smoothing fixes that but over-smooths on this tiny corpus. Laplace gives too much mass to unseen events, which is why a small k often beats k = 1.</p>
    </div>
  );
}

export default function LanguageModeling() {
  const countTrace = useMemo(() => ngramCountTrace('The cat sleeps on the mat. The dog sleeps on the mat.', 2, 30), []);
  const genModel = useMemo(() => new NGramModel({ order: 2, smoothing: 'none' }).fit(LM_CORPUS), []);
  const genTrace = useMemo(() => genModel.generate('the', 8, 3, 'sample'), [genModel]);
  return (
    <ModulePage
      slug="language-modeling"
      watch={<ConceptTheater title="Counting bigrams" subtitle="A language model is built from counts" trace={countTrace} render={(s: TraceStep<NGramTableState>) => <CountView s={s.current} />} badge={<SourceLabel kind="computed" />} />}
      experiments={[
        { id: 'predict', title: 'Next-word prediction', description: 'Probabilities with the formula behind each one.', node: <PredictExperiment /> },
        { id: 'generate', title: 'Text generation', description: 'Generate text token by token with a seed.', node: <GenerateExperiment /> },
      ]}
      code={
        <CodeStudio
          trace={genTrace}
          render={(s: TraceStep<GenState>) => <GenView s={s.current} />}
          code={{
            pseudocode: `pad each sentence with (n−1)·<s> and </s>\ncount every n-gram and (n−1)-gram context\ntokens ← prompt\nrepeat until </s> or max_len:\n    ctx ← last n−1 tokens\n    P(w|ctx) ← C(ctx w) / C(ctx)   for all w\n    w ← sample(P)   # or argmax for greedy\n    tokens.append(w)\nreturn tokens`,
            python: `import random\nfrom collections import Counter, defaultdict\n\ndef train_bigram(corpus):\n    counts = defaultdict(Counter)\n    for sent in corpus.lower().split("."):\n        toks = ["<s>"] + sent.split() + ["</s>"]\n        for a, b in zip(toks, toks[1:]):\n            counts[a][b] += 1\n    return counts\n\ndef generate(counts, start="the", n=8, seed=3):\n    random.seed(seed)\n    out = [start]\n    for _ in range(n):\n        nxt = counts[out[-1]]\n        if not nxt: break\n        w = random.choices(list(nxt), weights=nxt.values())[0]\n        if w == "</s>": break\n        out.append(w)\n    return " ".join(out)`,
            formulas: [
              { label: 'MLE bigram', tex: 'P(w_i\\mid w_{i-1}) = \\frac{C(w_{i-1}w_i)}{C(w_{i-1})}' },
              { label: 'Add-k smoothing', tex: 'P(w_i\\mid w_{i-1}) = \\frac{C(w_{i-1}w_i)+k}{C(w_{i-1})+k|V|}' },
              { label: 'Chain rule', tex: 'P(w_1\\dots w_N) = \\prod_i P(w_i \\mid w_1\\dots w_{i-1})' },
            ],
          }}
        />
      }
      analyze={<PerplexityAnalysis />}
    />
  );
}
