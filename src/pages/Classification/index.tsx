import { useMemo, useState } from 'react';
import { ModulePage } from '../../components/common/ModulePage';
import { ConceptTheater } from '../../components/concept-theater/ConceptTheater';
import { CodeStudio } from '../../components/code-editor/CodeStudio';
import { Badge, Button, Callout, Card, Select, Slider, SourceLabel, Stat, TextArea, Toggle, cx } from '../../components/common/ui';
import { Bar, MatrixView, TokenChip } from '../../components/common/viz';
import { ConfusionMatrixView, MetricsTable } from '../../components/visualizations/Metrics';
import { DatasetPicker, type ActiveDataset } from '../../components/datasets/DatasetPicker';
import type { TraceStep } from '../../types/trace';
import { trainAndEvaluate, naiveBayesTrace, MODEL_INFO, type ModelType, type FeatureType, type TrainConfig, type TrainedPipeline, type NBState } from '../../engines/classification';
import { explainPrediction } from '../../engines/classification/explain';
import { CLASSIFICATION_DATASETS } from '../../datasets';
import { downloadCSV, downloadJSON, printReport } from '../../utils/export';
import { usePublishFact } from '../shared';

const NB_DOCS = [
  { text: 'win money now', label: 'spam' },
  { text: 'free prize win', label: 'spam' },
  { text: 'meeting at noon', label: 'ham' },
  { text: 'lunch meeting tomorrow', label: 'ham' },
  { text: 'free lunch tomorrow', label: 'ham' },
];
const NB_QUERY = 'free money meeting';

export function NBView({ s }: { s: NBState }) {
  const labels = s.counts ? Object.keys(s.counts) : [...new Set(s.docs.map((d) => d.label))];
  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap gap-1.5">
        {s.docs.map((d, i) => (
          <span key={i} className="rounded-lg border border-line bg-card2 px-2 py-1 text-xs">
            <Badge tone={d.label === labels[0] ? 'cyan' : 'coral'}>{d.label}</Badge> {d.text}
          </span>
        ))}
      </div>
      {s.counts && (
        <MatrixView
          data={labels.map((l) => (s.likelihoods ? s.vocabulary.map((w) => s.likelihoods![l][w]) : s.counts![l]))}
          rowLabels={labels.map((l) => (s.likelihoods ? `P(w|${l})` : `count(w,${l})`))}
          colLabels={s.vocabulary}
          digits={s.likelihoods ? 3 : 0}
          highlightCol={s.activeTerm ? s.vocabulary.indexOf(s.activeTerm) : undefined}
          positiveOnly
        />
      )}
      {s.priors && (
        <div className="flex flex-wrap gap-2">
          {labels.map((l) => (
            <Badge key={l} tone="violet">
              P({l}) = {s.priors![l].toFixed(3)}
            </Badge>
          ))}
        </div>
      )}
      {s.queryTerms && (
        <div className="flex flex-wrap items-center gap-1">
          <span className="text-xs text-muted">Query:</span>
          {s.queryTerms.map((t, i) => (
            <TokenChip key={i} tone={t === s.activeTerm ? 'violet' : s.vocabulary.includes(t) ? 'cyan' : 'neutral'} strike={!s.vocabulary.includes(t)}>
              {t}
            </TokenChip>
          ))}
        </div>
      )}
      {s.logScores && (
        <div className="grid gap-2 sm:grid-cols-2">
          {labels.map((l) => (
            <div key={l} className={cx('rounded-xl border p-2 text-sm', s.predicted === l ? 'border-emerald bg-emerald/10' : 'border-line bg-card2')}>
              <div className="font-semibold">{l}</div>
              <div className="font-mono text-xs">log score = {s.logScores![l].toFixed(4)}</div>
              {s.posteriors && <div className="font-mono text-xs">posterior = {s.posteriors[l].toFixed(4)}</div>}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

const MODEL_TYPES = Object.keys(MODEL_INFO) as ModelType[];

function defaultConfig(): TrainConfig {
  return { model: 'naive-bayes', features: 'bow', testRatio: 0.3, seed: 42, removeStopWords: false, ngramMax: 1, hyper: { alpha: 1, lr: 0.5, epochs: 200, l2: 0.001, lambda: 0.01, k: 3, maxDepth: 6 } };
}

function ConfigPanel({ cfg, setCfg }: { cfg: TrainConfig; setCfg: (c: TrainConfig) => void }) {
  const set = (p: Partial<TrainConfig>) => setCfg({ ...cfg, ...p });
  const hyper = (p: Partial<TrainConfig['hyper']>) => setCfg({ ...cfg, hyper: { ...cfg.hyper, ...p } });
  return (
    <div className="flex flex-col gap-3">
      <Select<ModelType> label="Model" value={cfg.model} onChange={(v) => set({ model: v })} options={MODEL_TYPES.map((m) => ({ value: m, label: MODEL_INFO[m].name }))} />
      <p className="text-xs text-muted">{MODEL_INFO[cfg.model].description}</p>
      <Select<FeatureType> label="Features" value={cfg.features} onChange={(v) => set({ features: v })} options={[{ value: 'bow', label: 'Bag-of-Words counts' }, { value: 'binary', label: 'Binary presence' }, { value: 'tfidf', label: 'TF-IDF' }]} />
      <Slider label="Max n-gram" value={cfg.ngramMax} min={1} max={3} onChange={(v) => set({ ngramMax: v })} />
      <Toggle label="Remove stop words" checked={cfg.removeStopWords} onChange={(v) => set({ removeStopWords: v })} />
      <Slider label="Test split" value={cfg.testRatio} min={0.1} max={0.5} step={0.05} onChange={(v) => set({ testRatio: v })} format={(v) => `${Math.round(v * 100)}%`} />
      <Slider label="Random seed (split & init)" value={cfg.seed} min={1} max={100} onChange={(v) => set({ seed: v })} />
      {cfg.model === 'naive-bayes' && <Slider label="Smoothing α" value={cfg.hyper.alpha ?? 1} min={0.01} max={3} step={0.01} onChange={(v) => hyper({ alpha: v })} />}
      {cfg.model === 'logistic-regression' && (
        <>
          <Slider label="Learning rate" value={cfg.hyper.lr ?? 0.5} min={0.01} max={2} step={0.01} onChange={(v) => hyper({ lr: v })} />
          <Slider label="Epochs" value={cfg.hyper.epochs ?? 200} min={10} max={1000} step={10} onChange={(v) => hyper({ epochs: v })} />
          <Slider label="L2 regularization" value={cfg.hyper.l2 ?? 0.001} min={0} max={0.1} step={0.001} onChange={(v) => hyper({ l2: v })} />
        </>
      )}
      {cfg.model === 'svm' && (
        <>
          <Slider label="λ (regularization)" value={cfg.hyper.lambda ?? 0.01} min={0.0005} max={0.2} step={0.0005} onChange={(v) => hyper({ lambda: v })} />
          <Slider label="Epochs" value={cfg.hyper.epochs ?? 30} min={5} max={200} step={5} onChange={(v) => hyper({ epochs: v })} />
        </>
      )}
      {cfg.model === 'knn' && <Slider label="k neighbours" value={cfg.hyper.k ?? 3} min={1} max={15} onChange={(v) => hyper({ k: v })} />}
      {cfg.model === 'decision-tree' && <Slider label="Max depth" value={cfg.hyper.maxDepth ?? 6} min={1} max={20} onChange={(v) => hyper({ maxDepth: v })} />}
    </div>
  );
}

export function PredictionExplainer({ pipeline, trainTexts, initial }: { pipeline: TrainedPipeline; trainTexts: string[]; initial: string }) {
  const [text, setText] = useState(initial);
  const ex = useMemo(() => explainPrediction(pipeline, text, trainTexts), [pipeline, text, trainTexts]);
  usePublishFact('prediction', `The ${MODEL_INFO[pipeline.config.model].name} predicted "${ex.predicted}". ${ex.contributions.length ? `The terms that pushed most towards it: ${ex.contributions.filter((c) => c.contribution > 0).slice(0, 4).map((c) => c.term).join(', ') || 'none'}; against: ${ex.contributions.filter((c) => c.contribution < 0).slice(0, 3).map((c) => c.term).join(', ') || 'none'}.` : ex.method}${ex.unknownTerms.length ? ` Ignored unknown words: ${ex.unknownTerms.join(', ')}.` : ''}`);
  const maxC = Math.max(1e-9, ...ex.contributions.map((c) => Math.abs(c.contribution)));
  return (
    <Card title="Try your own text" subtitle="Prediction from the trained model, with a faithful explanation">
      <TextArea value={text} onChange={setText} rows={2} maxLength={2000} />
      <div className="mt-2 flex flex-wrap items-center gap-2">
        <Badge tone="emerald">Predicted: {ex.predicted}</Badge>
        <SourceLabel kind="computed" />
      </div>
      <div className="mt-3 grid gap-4 md:grid-cols-2">
        <div>
          <div className="mb-1 text-xs font-semibold text-muted">Class scores ({ex.scoreKind})</div>
          {ex.scores.map((s) => (
            <div key={s.label} className="flex justify-between border-b border-line py-1 font-mono text-sm">
              <span className={s.label === ex.predicted ? 'text-emerald' : ''}>{s.label}</span>
              <span>{s.score.toFixed(4)}</span>
            </div>
          ))}
          {pipeline.config.model === 'naive-bayes' && <p className="mt-1 text-xs text-muted">NB scores are log-likelihoods, not probabilities. Exponentiating and normalizing them gives over-confident posteriors because of the independence assumption.</p>}
        </div>
        <div>
          <div className="mb-1 text-xs font-semibold text-muted">{ex.method}</div>
          {ex.contributions.slice(0, 10).map((c) => (
            <div key={c.term} className="flex items-center gap-2 text-xs">
              <span className="w-24 truncate font-mono">{c.term}</span>
              <div className="relative h-3 flex-1 rounded bg-card2">
                <div className={cx('absolute top-0 h-3 rounded', c.contribution >= 0 ? 'left-1/2 bg-emerald' : 'right-1/2 bg-coral')} style={{ width: `${(Math.abs(c.contribution) / maxC) * 50}%` }} />
              </div>
              <span className="w-14 text-right font-mono">{c.contribution.toFixed(3)}</span>
            </div>
          ))}
          {ex.neighbours?.map((n, i) => (
            <div key={i} className="mb-1 rounded border border-line p-1.5 text-xs">
              <Badge>{n.label}</Badge> sim {n.similarity.toFixed(3)} — {n.text}
            </div>
          ))}
          {ex.unknownTerms.length > 0 && <p className="mt-2 text-xs text-amber">Not in the training vocabulary (ignored): {ex.unknownTerms.join(', ')}</p>}
        </div>
      </div>
    </Card>
  );
}

function Sandbox() {
  const [data, setData] = useState<ActiveDataset>(CLASSIFICATION_DATASETS[0]);
  const [cfg, setCfg] = useState<TrainConfig>(defaultConfig);
  const [pipe, setPipe] = useState<TrainedPipeline | null>(null);
  const [err, setErr] = useState('');
  const [cell, setCell] = useState<[number, number] | null>(null);
  const train = () => {
    setErr('');
    try {
      setPipe(trainAndEvaluate(data.texts, data.labels, cfg));
      setCell(null);
    } catch (e) {
      setPipe(null);
      setErr((e as Error).message);
    }
  };
  const cellExamples = pipe && cell ? pipe.testPredictions.filter((p) => p.actual === pipe.labels[cell[0]] && p.predicted === pipe.labels[cell[1]]) : [];
  return (
    <div className="grid gap-4 xl:grid-cols-[20rem_1fr]">
      <div className="flex flex-col gap-4">
        <Card title="1 · Dataset">
          <DatasetPicker value={data} onChange={(d) => { setData(d); setPipe(null); }} />
        </Card>
        <Card title="2 · Model">
          <ConfigPanel cfg={cfg} setCfg={setCfg} />
          <Button variant="primary" className="mt-3 w-full" onClick={train}>Train &amp; evaluate</Button>
        </Card>
      </div>
      <div className="flex flex-col gap-4">
        {err && <Callout kind="error" title="Training failed">{err}</Callout>}
        {!pipe && !err && <Callout kind="info">Choose a dataset and model, then press <strong>Train &amp; evaluate</strong>. The vectorizer and model are fit on the training split only; metrics come from the held-out test split.</Callout>}
        {pipe && (
          <>
            <div className="grid grid-cols-2 gap-2 md:grid-cols-4">
              <Stat label="Accuracy" value={pipe.report.accuracy.toFixed(3)} />
              <Stat label="Macro F1" value={pipe.report.macro.f1.toFixed(3)} tone="cyan" />
              <Stat label="Train / test" value={`${pipe.split.trainIdx.length} / ${pipe.split.testIdx.length}`} tone="emerald" />
              <Stat label="Train time" value={`${pipe.trainTimeMs.toFixed(1)} ms`} tone="amber" sub={`vocab ${pipe.vocabularySize}`} />
            </div>
            <Callout kind="warning">With only {pipe.split.testIdx.length} test samples, one prediction changes accuracy by {(100 / pipe.split.testIdx.length).toFixed(1)} points. Change the seed to see how much the score varies.</Callout>
            <div className="grid gap-4 lg:grid-cols-2">
              <Card title="Confusion matrix" subtitle="Click a cell to see its test examples">
                <ConfusionMatrixView cm={pipe.confusion} onCellClick={(a, b) => setCell([a, b])} selected={cell} />
                {cell && (
                  <div className="mt-2 flex flex-col gap-1">
                    {cellExamples.length ? cellExamples.map((p, i) => <div key={i} className="rounded border border-line p-1.5 text-xs">{p.text}</div>) : <span className="text-xs text-muted">No examples in this cell.</span>}
                  </div>
                )}
              </Card>
              <Card title="Classification report">
                <MetricsTable report={pipe.report} />
              </Card>
            </div>
            <PredictionExplainer pipeline={pipe} trainTexts={data.texts} initial={data.texts[pipe.split.testIdx[0]] ?? ''} />
            <Card title="Test-set predictions" actions={
              <>
                <Button size="sm" onClick={() => downloadCSV([['text', 'actual', 'predicted'], ...pipe.testPredictions.map((p) => [p.text, p.actual, p.predicted])], 'predictions.csv')}>CSV</Button>
                <Button size="sm" onClick={() => downloadJSON({ dataset: data.name, config: pipe.config, report: pipe.report, confusion: pipe.confusion }, 'classification-results.json')}>JSON</Button>
                <Button size="sm" onClick={() => printReport(`Classification report: ${data.name}`, [
                  { heading: 'Configuration', body: [['Model', MODEL_INFO[pipe.config.model].name], ['Features', pipe.config.features], ['Test split', String(pipe.config.testRatio)], ['Seed', String(pipe.config.seed)]] },
                  { heading: 'Metrics', body: [['Class', 'Precision', 'Recall', 'F1', 'Support'], ...pipe.report.perClass.map((c) => [c.label, c.precision.toFixed(3), c.recall.toFixed(3), c.f1.toFixed(3), String(c.support)]), ['Accuracy', pipe.report.accuracy.toFixed(3), '', '', String(pipe.report.total)]] },
                ])}>PDF</Button>
              </>
            }>
              <div className="max-h-64 overflow-auto">
                <table className="w-full text-sm">
                  <tbody>
                    {pipe.testPredictions.map((p, i) => (
                      <tr key={i} className="border-t border-line">
                        <td className="p-1.5">{p.text}</td>
                        <td className="p-1.5"><Badge>{p.actual}</Badge></td>
                        <td className="p-1.5"><Badge tone={p.actual === p.predicted ? 'emerald' : 'coral'}>{p.predicted}</Badge></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>
          </>
        )}
      </div>
    </div>
  );
}

function NBExperiment() {
  const [query, setQuery] = useState(NB_QUERY);
  const [alpha, setAlpha] = useState(1);
  const trace = useMemo(() => naiveBayesTrace(NB_DOCS, query, alpha), [query, alpha]);
  const final = trace[trace.length - 1].current;
  return (
    <div className="flex flex-col gap-3">
      <div className="grid gap-3 md:grid-cols-[1fr_14rem]">
        <TextArea value={query} onChange={setQuery} rows={1} label="Message to classify" maxLength={300} />
        <Slider label="Laplace α" value={alpha} min={0.01} max={3} step={0.01} onChange={setAlpha} />
      </div>
      <NBView s={final} />
      <p className="text-xs text-muted">Set α close to 0 and classify a message containing a word seen in only one class: that class's probability for the other class collapses towards zero. This is the zero-frequency problem smoothing solves.</p>
    </div>
  );
}

function Comparison() {
  const [dsId, setDsId] = useState(CLASSIFICATION_DATASETS[1].id);
  const [seed, setSeed] = useState(42);
  const ds = CLASSIFICATION_DATASETS.find((d) => d.id === dsId)!;
  const results = useMemo(
    () =>
      MODEL_TYPES.map((m) => {
        try {
          const p = trainAndEvaluate(ds.texts, ds.labels, { ...defaultConfig(), model: m, features: m === 'knn' ? 'tfidf' : 'bow', seed });
          return { m, acc: p.report.accuracy, f1: p.report.macro.f1, t: p.trainTimeMs, inf: p.inferenceTimeMs, err: '' };
        } catch (e) {
          return { m, acc: 0, f1: 0, t: 0, inf: 0, err: (e as Error).message };
        }
      }),
    [ds, seed],
  );
  return (
    <Card title="Model comparison on the same split" subtitle="All five models trained on identical train/test data" actions={
      <>
        <Select<string> value={dsId} onChange={setDsId} options={CLASSIFICATION_DATASETS.map((d) => ({ value: d.id, label: d.name }))} />
      </>
    }>
      <Slider label="Seed" value={seed} min={1} max={100} onChange={setSeed} />
      <div className="mt-3 flex flex-col gap-2">
        {results.map((r) => (
          <div key={r.m} className="grid grid-cols-[10rem_1fr_6rem] items-center gap-2 text-sm">
            <span>{MODEL_INFO[r.m].name}</span>
            <Bar value={r.f1} max={1} tone="violet" right={`F1 ${r.f1.toFixed(3)}`} />
            <span className="text-right font-mono text-xs text-muted">acc {r.acc.toFixed(3)} · {r.t.toFixed(1)}ms</span>
          </div>
        ))}
      </div>
      <p className="mt-3 text-sm text-muted">KNN uses TF-IDF here; the others use counts. Rankings change with the seed because the test sets are tiny, so don't read too much into a single run. On large text datasets, linear models (LR, SVM) and Naive Bayes are strong, fast baselines.</p>
      <SourceLabel kind="computed" />
    </Card>
  );
}

export default function Classification() {
  const trace = useMemo(() => naiveBayesTrace(NB_DOCS, NB_QUERY), []);
  const render = (s: TraceStep<NBState>) => <NBView s={s.current} />;
  return (
    <ModulePage
      slug="classification"
      watch={<ConceptTheater title="Naive Bayes, step by step" subtitle={`Classifying "${NB_QUERY}"`} trace={trace} render={render} badge={<SourceLabel kind="computed" />} />}
      experiments={[
        { id: 'sandbox', title: 'Dataset & model sandbox', description: 'Train five classifiers on built-in or uploaded data.', node: <Sandbox /> },
        { id: 'nb', title: 'Naive Bayes calculator', description: 'Change the query and smoothing.', node: <NBExperiment /> },
      ]}
      code={
        <CodeStudio
          trace={trace}
          render={render}
          code={{
            pseudocode: `docs ← labelled training documents\ncount[c][w] ← occurrences of w in class c\nP(c) ← |docs in c| / |docs|\nP(w|c) ← (count[c][w] + α) / (Σ_w count[c][w] + α|V|)\nterms ← tokenize(query) ∩ V\nscore[c] ← log P(c) + Σ_{w∈terms} log P(w|c)\nreturn argmax_c score[c]`,
            python: `from sklearn.feature_extraction.text import CountVectorizer\nfrom sklearn.naive_bayes import MultinomialNB\n\ntexts = ${JSON.stringify(NB_DOCS.map((d) => d.text))}\nlabels = ${JSON.stringify(NB_DOCS.map((d) => d.label))}\nvec = CountVectorizer()\nX = vec.fit_transform(texts)\nclf = MultinomialNB(alpha=1.0).fit(X, labels)\nq = vec.transform(["${NB_QUERY}"])\nprint(clf.predict(q), clf.predict_proba(q))`,
            formulas: [
              { label: 'Bayes rule', tex: 'P(c\\mid d) = \\frac{P(c)\\,P(d\\mid c)}{P(d)}' },
              { label: 'Naive independence', tex: '\\hat c = \\arg\\max_c \\Big[\\log P(c) + \\sum_{w\\in d}\\log P(w\\mid c)\\Big]' },
              { label: 'Laplace smoothing', tex: 'P(w\\mid c) = \\frac{\\text{count}(w,c)+\\alpha}{\\sum_{w\'}\\text{count}(w\',c) + \\alpha|V|}' },
            ],
            dependencies: 'scikit-learn',
          }}
        />
      }
      analyze={<Comparison />}
    />
  );
}
