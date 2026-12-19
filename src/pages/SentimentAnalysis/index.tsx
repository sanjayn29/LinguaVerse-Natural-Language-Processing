import { useMemo, useState } from 'react';
import { ModulePage } from '../../components/common/ModulePage';
import { ConceptTheater } from '../../components/concept-theater/ConceptTheater';
import { CodeStudio } from '../../components/code-editor/CodeStudio';
import { Badge, Button, Callout, Card, SourceLabel, Stat, TextArea, cx } from '../../components/common/ui';
import { Tex, TokenChip } from '../../components/common/viz';
import { ModelLoader, useModelReady } from '../../components/common/ModelLoader';
import { ConfusionMatrixView, MetricsTable } from '../../components/visualizations/Metrics';
import { makeTracer, type TraceStep } from '../../types/trace';
import { lexiconSentiment, aspectSentiment, SENTIMENT_LEXICON, type TokenContribution } from '../../engines/linguistics/sentiment';
import { trainAndEvaluate, predict } from '../../engines/classification';
import { confusionMatrix, classificationReport } from '../../engines/evaluation';
import { SENTIMENT_DATASET } from '../../datasets';
import { useDebounced, useModelRunner } from '../shared';

const ALPHA = 15;

interface LexState {
  tokens: string[];
  contributions: TokenContribution[];
  active: number;
  raw: number;
  compound?: number;
  label?: string;
}

function lexTrace(text: string): TraceStep<LexState>[] {
  const r = lexiconSentiment(text);
  const tokens = text.split(/\s+/).filter(Boolean);
  const t = makeTracer<LexState>();
  t.push({ title: 'Input', current: { tokens, contributions: [], active: -1, raw: 0 }, explanation: 'Look up every word in a sentiment lexicon. Words not in the lexicon contribute nothing.', codeLine: 1 });
  let raw = 0;
  r.contributions.forEach((c, i) => {
    raw += c.final;
    t.push({
      title: `${c.token}: ${c.final >= 0 ? '+' : ''}${c.final.toFixed(2)}`,
      current: { tokens, contributions: r.contributions.slice(0, i + 1), active: i, raw },
      explanation: `"${c.token}" has lexicon valence ${c.base}. ${c.modifiers.length ? 'Rules applied: ' + c.modifiers.join('; ') + '.' : 'No modifier rules applied.'} Final contribution ${c.final.toFixed(3)}.`,
      operation: `running sum = ${raw.toFixed(3)}`,
      codeLine: c.modifiers.some((m) => m.includes('negated')) ? 4 : c.modifiers.some((m) => m.includes('booster')) ? 3 : c.modifiers.some((m) => m.includes('but')) ? 5 : 2,
      variables: { token: c.token, base: c.base, final: c.final, sum: raw },
    });
  });
  t.push({
    title: `${r.label} (${r.compound.toFixed(3)})`,
    current: { tokens, contributions: r.contributions, active: -1, raw: r.raw, compound: r.compound, label: r.label },
    operation: `compound = ${r.raw.toFixed(3)} / √(${r.raw.toFixed(3)}² + ${ALPHA}) = ${r.compound.toFixed(3)}`,
    explanation: `Normalize the sum into (−1, 1). Compound ≥ 0.05 → positive, ≤ −0.05 → negative, otherwise neutral. The compound is a score, not a probability.`,
    codeLine: 6,
    output: r.label,
  });
  return t.steps;
}

function LexView({ s }: { s: LexState }) {
  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap gap-1.5">
        {s.contributions.map((c, i) => (
          <div key={i} className="flex flex-col items-center">
            <TokenChip tone={c.final > 0 ? 'emerald' : c.final < 0 ? 'coral' : 'neutral'} active={i === s.active}>
              {c.token}
            </TokenChip>
            <span className="font-mono text-[10px] text-muted">
              {c.base} → {c.final.toFixed(2)}
            </span>
          </div>
        ))}
        {s.contributions.length === 0 && <span className="text-sm text-muted">{s.tokens.join(' ')}</span>}
      </div>
      <div className="relative h-4 rounded-full bg-gradient-to-r from-coral via-card2 to-emerald">
        <div className="absolute top-[-4px] h-6 w-1 rounded bg-fg transition-all" style={{ left: `${(((s.compound ?? s.raw / Math.sqrt(s.raw * s.raw + ALPHA)) + 1) / 2) * 100}%` }} />
      </div>
      <div className="flex justify-between text-xs text-muted">
        <span>−1 negative</span>
        <span>neutral</span>
        <span>positive +1</span>
      </div>
      {s.label && <Badge tone={s.label === 'positive' ? 'emerald' : s.label === 'negative' ? 'coral' : 'neutral'}>{s.label} · compound {s.compound?.toFixed(3)}</Badge>}
    </div>
  );
}

function CompareExperiment() {
  const [text, setText] = useState("The battery isn't great, but the camera is absolutely amazing!");
  const deb = useDebounced(text);
  const lex = useMemo(() => lexiconSentiment(deb), [deb]);
  const nb = useMemo(() => trainAndEvaluate(SENTIMENT_DATASET.texts, SENTIMENT_DATASET.labels, { model: 'naive-bayes', features: 'bow', testRatio: 0.2, seed: 7, removeStopWords: false, ngramMax: 2, hyper: { alpha: 1 } }), []);
  const nbPred = predict(nb, deb);
  const ready = useModelReady('sentiment');
  const model = useModelRunner<Array<{ label: string; score: number }>>('sentiment');
  const examples = ['Not bad at all.', 'Great, another delay. Just what I needed.', 'The food was okay.', 'I would never buy this again.', 'Absolutely loved it!!!'];
  return (
    <div className="flex flex-col gap-3">
      <TextArea value={text} onChange={setText} rows={2} label="Review" maxLength={2000} />
      <div className="flex flex-wrap gap-1">
        {examples.map((e) => (
          <Button key={e} size="sm" variant="ghost" onClick={() => setText(e)}>
            {e}
          </Button>
        ))}
      </div>
      <div className="grid gap-3 lg:grid-cols-3">
        <Card title="1 · Lexicon + rules">
          <SourceLabel kind="computed" />
          <div className="mt-2">
            <LexView s={{ tokens: [], contributions: lex.contributions, active: -1, raw: lex.raw, compound: lex.compound, label: lex.label }} />
          </div>
        </Card>
        <Card title="2 · Naive Bayes (trained here)">
          <SourceLabel kind="computed">{SENTIMENT_DATASET.texts.length} reviews, unigrams + bigrams</SourceLabel>
          <div className="mt-2 flex flex-col gap-1">
            <Badge tone={nbPred.label === 'positive' ? 'emerald' : nbPred.label === 'negative' ? 'coral' : 'neutral'}>{nbPred.label}</Badge>
            {nb.labels.map((l, i) => (
              <div key={l} className="flex justify-between font-mono text-xs">
                <span>{l}</span>
                <span>log score {nbPred.scores[i].toFixed(3)}</span>
              </div>
            ))}
            <p className="mt-1 text-xs text-muted">Test accuracy on held-out reviews: {nb.report.accuracy.toFixed(3)} ({nb.split.testIdx.length} samples).</p>
          </div>
        </Card>
        <Card title="3 · DistilBERT (optional)">
          <ModelLoader id="sentiment" compact />
          {ready && (
            <Button className="mt-2" size="sm" variant="primary" disabled={model.busy} onClick={() => model.run(deb)}>
              {model.busy ? 'Running…' : 'Run model'}
            </Button>
          )}
          {model.error && <Callout kind="error">{model.error}</Callout>}
          {model.result && (
            <div className="mt-2 flex flex-col gap-1">
              <SourceLabel kind="model">SST-2 fine-tuned · {model.ms.toFixed(0)} ms</SourceLabel>
              {model.result.map((r) => (
                <Badge key={r.label} tone={r.label === 'POSITIVE' ? 'emerald' : 'coral'}>
                  {r.label} · softmax {r.score.toFixed(4)}
                </Badge>
              ))}
              <p className="text-xs text-muted">This model was trained only on positive and negative labels, so it has no neutral class. A high softmax score does not mean the prediction is correct.</p>
            </div>
          )}
        </Card>
      </div>
    </div>
  );
}

function AspectExperiment() {
  const [text, setText] = useState('The camera is excellent and the screen is bright, but the battery life is terrible and the price is too high.');
  const deb = useDebounced(text);
  const aspects = useMemo(() => aspectSentiment(deb), [deb]);
  const overall = lexiconSentiment(deb);
  return (
    <div className="flex flex-col gap-3">
      <TextArea value={text} onChange={setText} rows={3} label="Review" maxLength={3000} />
      <div className="flex flex-wrap gap-2">
        <Badge>Overall: {overall.label} ({overall.compound.toFixed(3)})</Badge>
        <SourceLabel kind="computed">clause splitting + lexicon per aspect</SourceLabel>
      </div>
      <div className="grid gap-2 md:grid-cols-2">
        {aspects.map((a, i) => (
          <div key={i} className={cx('rounded-xl border p-3', a.label === 'positive' ? 'border-emerald/40 bg-emerald/5' : a.label === 'negative' ? 'border-coral/40 bg-coral/5' : 'border-line bg-card2')}>
            <div className="flex items-center justify-between">
              <span className="font-semibold">{a.aspect}</span>
              <Badge tone={a.label === 'positive' ? 'emerald' : a.label === 'negative' ? 'coral' : 'neutral'}>
                {a.label} {a.compound.toFixed(2)}
              </Badge>
            </div>
            <p className="mt-1 text-sm text-muted">“{a.clause}”</p>
            {a.evidence.length > 0 && <p className="text-xs">Evidence: {a.evidence.join(', ')}</p>}
          </div>
        ))}
      </div>
      {aspects.length === 0 && <Callout kind="info">No known aspect terms found. The detector looks for words such as camera, battery, screen, price, food and service.</Callout>}
    </div>
  );
}

function EvaluationAnalysis() {
  const nb = useMemo(() => trainAndEvaluate(SENTIMENT_DATASET.texts, SENTIMENT_DATASET.labels, { model: 'naive-bayes', features: 'bow', testRatio: 0.3, seed: 11, removeStopWords: false, ngramMax: 2, hyper: { alpha: 1 } }), []);
  const testTexts = nb.split.testIdx.map((i) => SENTIMENT_DATASET.texts[i]);
  const actual = nb.split.testIdx.map((i) => SENTIMENT_DATASET.labels[i]);
  const lexPred = testTexts.map((t) => lexiconSentiment(t).label);
  const lexCm = confusionMatrix(actual, lexPred, nb.labels);
  const lexRep = classificationReport(lexCm);
  return (
    <div className="flex flex-col gap-4">
      <Callout kind="real">Both methods are scored on the same {actual.length} held-out reviews. Naive Bayes never saw them during training; the lexicon needs no training.</Callout>
      <div className="grid grid-cols-2 gap-2">
        <Stat label="Lexicon accuracy" value={lexRep.accuracy.toFixed(3)} tone="amber" />
        <Stat label="Naive Bayes accuracy" value={nb.report.accuracy.toFixed(3)} tone="violet" />
      </div>
      <div className="grid gap-4 lg:grid-cols-2">
        <Card title="Lexicon + rules">
          <ConfusionMatrixView cm={lexCm} />
          <div className="mt-3"><MetricsTable report={lexRep} /></div>
        </Card>
        <Card title="Naive Bayes">
          <ConfusionMatrixView cm={nb.confusion} />
          <div className="mt-3"><MetricsTable report={nb.report} /></div>
        </Card>
      </div>
      <p className="text-sm text-muted">The lexicon has {Object.keys(SENTIMENT_LEXICON).length} entries written for LinguaVerse. It is inspired by VADER's rules (negation, boosters, "but"), but it is not the VADER lexicon. Lexicons work without training data but miss domain words ("the battery drains" is negative but contains no sentiment word). Trained classifiers learn domain words, but need labelled data.</p>
    </div>
  );
}

export default function SentimentAnalysis() {
  const theater = useMemo(() => lexTrace("The movie wasn't bad, but the ending was extremely good!"), []);
  const codeTrace = useMemo(() => lexTrace('The service was not very good'), []);
  const render = (s: TraceStep<LexState>) => <LexView s={s.current} />;
  return (
    <ModulePage
      slug="sentiment"
      watch={<ConceptTheater title="Lexicon sentiment with rules" subtitle="Negation, intensifiers and contrast" trace={theater} render={render} badge={<SourceLabel kind="computed" />} />}
      experiments={[
        { id: 'compare', title: 'Lexicon vs Naive Bayes vs Transformer', description: 'Three approaches on the same text.', node: <CompareExperiment /> },
        { id: 'aspect', title: 'Aspect-based sentiment', description: 'Sentiment per product feature.', node: <AspectExperiment /> },
      ]}
      code={
        <CodeStudio
          trace={codeTrace}
          render={render}
          code={{
            pseudocode: `for each token w at position i:\n    s ← LEXICON[w] (skip if absent)\n    if previous word is a booster: s ← s ± boost\n    if a negator occurs in the 3 previous words: s ← s × (−0.75)\n    if sentence contains "but": s × 0.5 before, × 1.5 after\n    total ← total + s\ncompound ← total / √(total² + 15)`,
            python: `from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer\n\nsia = SentimentIntensityAnalyzer()\nfor text in ["The service was not very good",\n             "The movie wasn't bad, but the ending was extremely good!"]:\n    print(text, sia.polarity_scores(text))`,
            formulas: [{ label: 'Compound normalization', tex: '\\text{compound} = \\frac{x}{\\sqrt{x^2 + \\alpha}},\\quad \\alpha = 15' }],
            dependencies: 'vaderSentiment (real VADER; scores will differ from this educational lexicon)',
          }}
        />
      }
      analyze={
        <>
          <EvaluationAnalysis />
          <div className="mt-4">
            <Tex tex="\\text{label} = \\begin{cases}\\text{positive} & c \\ge 0.05\\\\ \\text{negative} & c \\le -0.05\\\\ \\text{neutral} & \\text{otherwise}\\end{cases}" />
          </div>
        </>
      }
    />
  );
}
