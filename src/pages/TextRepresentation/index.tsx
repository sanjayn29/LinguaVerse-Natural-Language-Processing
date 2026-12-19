import { useMemo, useState } from 'react';
import { ModulePage } from '../../components/common/ModulePage';
import { ConceptTheater } from '../../components/concept-theater/ConceptTheater';
import { CodeStudio } from '../../components/code-editor/CodeStudio';
import { Badge, Button, Callout, Card, Select, Slider, SourceLabel, Stat, TextArea, Toggle, cx } from '../../components/common/ui';
import { MatrixView, Tex, TokenChip } from '../../components/common/viz';
import type { TraceStep } from '../../types/trace';
import { bowTrace, tfidfReport, cosineBreakdown, oneHot, ngrams, type BowState, type TfMethod, type IdfMethod, type NormMethod } from '../../engines/vectorization';
import { basicTokens } from '../../engines/preprocessing';
import { cosine } from '../../utils/math';
import { SIMILARITY_PAIRS } from '../../datasets';
import { downloadCSV, matrixToPNG } from '../../utils/export';
import { useDebounced, usePublishFact } from '../shared';

const DOCS = ['the cat sat on the mat', 'the dog sat on the log', 'the cat chased the dog'];

function BowView({ s }: { s: BowState }) {
  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-col gap-1">
        {s.docs.map((_, i) => (
          <div key={i} className={cx('flex flex-wrap items-center gap-1 rounded-lg px-2 py-1', s.activeDoc === i && 'bg-violet/10')}>
            <span className="mr-1 font-mono text-xs text-muted">D{i + 1}</span>
            {(s.tokens[i] ?? []).map((t, j) => (
              <TokenChip key={j} tone={t === s.activeTerm ? 'violet' : 'neutral'} active={t === s.activeTerm && s.activeDoc === i}>
                {t}
              </TokenChip>
            ))}
          </div>
        ))}
      </div>
      {s.vocabulary.length > 0 && (
        <MatrixView data={s.matrix.length ? s.matrix : s.docs.map(() => s.vocabulary.map(() => 0))} rowLabels={s.docs.map((_, i) => `D${i + 1}`)} colLabels={s.vocabulary} digits={0} highlightRow={s.activeDoc} highlightCol={s.activeTerm ? s.vocabulary.indexOf(s.activeTerm) : undefined} />
      )}
    </div>
  );
}

function DocsEditor({ docs, setDocs }: { docs: string[]; setDocs: (d: string[]) => void }) {
  return (
    <div className="flex flex-col gap-2">
      {docs.map((d, i) => (
        <div key={i} className="flex items-center gap-2">
          <span className="font-mono text-xs text-muted">D{i + 1}</span>
          <input className="w-full rounded-lg border border-line bg-card2 px-3 py-1.5 font-mono text-sm" value={d} maxLength={300} onChange={(e) => setDocs(docs.map((x, j) => (j === i ? e.target.value : x)))} aria-label={`Document ${i + 1}`} />
          {docs.length > 2 && (
            <Button size="sm" variant="ghost" onClick={() => setDocs(docs.filter((_, j) => j !== i))} aria-label={`Remove document ${i + 1}`}>
              ✕
            </Button>
          )}
        </div>
      ))}
      {docs.length < 8 && (
        <Button size="sm" onClick={() => setDocs([...docs, 'a new document'])}>
          + Add document
        </Button>
      )}
    </div>
  );
}

function BowExperiment() {
  const [docs, setDocs] = useState(DOCS);
  const [n, setN] = useState(1);
  const [stop, setStop] = useState(false);
  const [binary, setBinary] = useState(false);
  const deb = useDebounced(docs);
  const trace = useMemo(() => bowTrace(deb, { ngramMin: 1, ngramMax: n, removeStopWords: stop, binary }), [deb, n, stop, binary]);
  const final = trace[trace.length - 1].current;
  const sparsity = final.matrix.length ? final.matrix.flat().filter((x) => x === 0).length / final.matrix.flat().length : 0;
  const oh = useMemo(() => oneHot(basicTokens(deb[0] ?? '')), [deb]);
  return (
    <div className="grid gap-4 xl:grid-cols-[20rem_1fr]">
      <div className="flex flex-col gap-3">
        <DocsEditor docs={docs} setDocs={setDocs} />
        <Slider label="Max n-gram size" value={n} min={1} max={3} onChange={setN} />
        <Toggle label="Remove stop words" checked={stop} onChange={setStop} />
        <Toggle label="Binary counts (presence only)" checked={binary} onChange={setBinary} />
      </div>
      <div className="flex flex-col gap-3">
        <div className="grid grid-cols-3 gap-2">
          <Stat label="Vocabulary" value={final.vocabulary.length} />
          <Stat label="Matrix shape" value={`${final.matrix.length}×${final.vocabulary.length}`} tone="cyan" />
          <Stat label="Sparsity" value={`${(sparsity * 100).toFixed(0)}%`} tone="amber" sub="zero cells" />
        </div>
        <BowView s={final} />
        <div className="flex gap-2">
          <Button size="sm" onClick={() => downloadCSV([['doc', ...final.vocabulary], ...final.matrix.map((r, i) => [`D${i + 1}`, ...r])], 'bow-matrix.csv')}>Export CSV</Button>
        </div>
        <Card title="One-hot encoding of D1" subtitle="One row per token, one column per vocabulary word; exactly one 1 per row">
          <MatrixView data={oh.vectors} rowLabels={basicTokens(deb[0] ?? '')} colLabels={oh.vocabulary} digits={0} cellSize="sm" positiveOnly />
          <p className="mt-2 text-xs text-muted">Every pair of different words has a dot product of 0, so one-hot vectors cannot express that "cat" is closer to "dog" than to "mat". Embeddings (Module 06) fix this.</p>
        </Card>
      </div>
    </div>
  );
}

function TfidfExperiment() {
  const [docs, setDocs] = useState(DOCS);
  const [tf, setTf] = useState<TfMethod>('raw');
  const [idf, setIdf] = useState<IdfMethod>('smooth');
  const [norm, setNorm] = useState<NormMethod>('l2');
  const [sel, setSel] = useState<[number, number] | null>([0, 0]);
  const deb = useDebounced(docs);
  const r = useMemo(() => tfidfReport(deb, { tf, idf, norm }), [deb, tf, idf, norm]);
  const [di, ti] = sel && sel[0] < r.nDocs && sel[1] < r.vocabulary.length ? sel : [0, 0];
  const term = r.vocabulary[ti];
  const count = r.counts[di]?.[ti] ?? 0;
  const len = r.counts[di]?.reduce((a, b) => a + b, 0) ?? 0;
  const df = r.df[ti];
  const idfTex = idf === 'smooth' ? `\\ln\\frac{1+${r.nDocs}}{1+${df}} + 1` : idf === 'standard' ? `\\ln\\frac{${r.nDocs}}{${df}} + 1` : '1';
  const tfTex = tf === 'raw' ? `${count}` : tf === 'binary' ? `\\mathbb{1}[${count}>0]` : tf === 'log' ? `1+\\ln ${count}` : `\\frac{${count}}{${len}}`;
  return (
    <div className="grid gap-4 xl:grid-cols-[20rem_1fr]">
      <div className="flex flex-col gap-3">
        <DocsEditor docs={docs} setDocs={setDocs} />
        <Select<TfMethod> label="TF variant" value={tf} onChange={setTf} options={[{ value: 'raw', label: 'Raw count' }, { value: 'binary', label: 'Binary' }, { value: 'log', label: 'Log (1 + ln count)' }, { value: 'frequency', label: 'Frequency (count / length)' }]} />
        <Select<IdfMethod> label="IDF variant" value={idf} onChange={setIdf} options={[{ value: 'smooth', label: 'Smooth: ln((1+N)/(1+df)) + 1  (scikit-learn default)' }, { value: 'standard', label: 'Standard: ln(N/df) + 1' }, { value: 'none', label: 'None (TF only)' }]} />
        <Select<NormMethod> label="Normalization" value={norm} onChange={setNorm} options={[{ value: 'l2', label: 'L2 (unit length)' }, { value: 'l1', label: 'L1' }, { value: 'none', label: 'None' }]} />
        <Callout kind="real" title="Verified">The engine reproduces scikit-learn's TfidfVectorizer weights (smooth idf, L2) in the unit tests.</Callout>
      </div>
      <div className="flex flex-col gap-3">
        <p className="text-sm text-muted">Click any cell to see its calculation.</p>
        <MatrixView data={r.weights} rowLabels={deb.map((_, i) => `D${i + 1}`)} colLabels={r.vocabulary} digits={3} onCellClick={(a, b) => setSel([a, b])} selected={[di, ti]} positiveOnly />
        {term && (
          <Card title={<>Calculation for <span className="font-mono text-violet">"{term}"</span> in D{di + 1}</>}>
            <div className="flex flex-col gap-2 text-sm">
              <div><Tex tex={`\\text{tf} = ${tfTex} = ${r.tf[di][ti].toFixed(4)}`} /></div>
              <div><Tex tex={`\\text{idf} = ${idfTex} = ${r.idf[ti].toFixed(4)}`} /> <span className="text-xs text-muted">(term appears in {df} of {r.nDocs} documents)</span></div>
              <div><Tex tex={`\\text{tf}\\times\\text{idf} = ${r.raw[di][ti].toFixed(4)}`} /></div>
              <div><Tex tex={`\\text{after ${norm.toUpperCase()} normalization} = ${r.weights[di][ti].toFixed(4)}`} /></div>
            </div>
          </Card>
        )}
        <Card title="Inverse document frequency per term">
          <MatrixView data={[r.df, r.idf]} rowLabels={['df', 'idf']} colLabels={r.vocabulary} digits={3} heat={false} />
          <p className="mt-2 text-xs text-muted">Words in every document (like "the") get the lowest idf. Rare words get the highest, so they dominate the TF-IDF vector.</p>
        </Card>
        <Button size="sm" onClick={() => matrixToPNG(r.weights, deb.map((_, i) => `D${i + 1}`), r.vocabulary, 'TF-IDF weights', 'tfidf-heatmap.png')}>Export heatmap PNG</Button>
      </div>
    </div>
  );
}

function CosineExperiment() {
  const [a, setA] = useState(SIMILARITY_PAIRS[0][0]);
  const [b, setB] = useState(SIMILARITY_PAIRS[0][1]);
  const [mode, setMode] = useState<'count' | 'tfidf'>('count');
  const da = useDebounced(a);
  const db = useDebounced(b);
  const c = useMemo(() => cosineBreakdown(da, db, mode), [da, db, mode]);
  usePublishFact('similarity', `Cosine similarity of the two texts is ${c.similarity.toFixed(3)} (${mode}). It is the dot product (${c.dot.toFixed(3)}) divided by the product of vector lengths (${c.normA.toFixed(3)} × ${c.normB.toFixed(3)}). Only shared words contribute to the dot product.`);
  const angle = (Math.acos(Math.max(-1, Math.min(1, c.similarity))) * 180) / Math.PI;
  const rad = (angle * Math.PI) / 180;
  return (
    <div className="flex flex-col gap-3">
      <div className="grid gap-3 md:grid-cols-2">
        <TextArea value={a} onChange={setA} rows={2} label="Text A" maxLength={500} />
        <TextArea value={b} onChange={setB} rows={2} label="Text B" maxLength={500} />
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <Select<'count' | 'tfidf'> value={mode} onChange={setMode} options={[{ value: 'count', label: 'Count vectors' }, { value: 'tfidf', label: 'TF-IDF vectors (fit on A and B)' }]} />
        {SIMILARITY_PAIRS.map(([x, y], i) => (
          <Button key={i} size="sm" variant="ghost" onClick={() => { setA(x); setB(y); }}>
            Pair {i + 1}
          </Button>
        ))}
      </div>
      <div className="grid gap-4 lg:grid-cols-[16rem_1fr]">
        <Card title="Angle between vectors">
          <svg viewBox="-10 -110 130 120" className="w-full max-w-[14rem]" role="img" aria-label={`Angle ${angle.toFixed(1)} degrees`}>
            <line x1={0} y1={0} x2={100} y2={0} stroke="var(--violet)" strokeWidth={3} />
            <line x1={0} y1={0} x2={100 * Math.cos(rad)} y2={-100 * Math.sin(rad)} stroke="var(--cyan)" strokeWidth={3} />
            <path d={`M 30 0 A 30 30 0 0 0 ${30 * Math.cos(rad)} ${-30 * Math.sin(rad)}`} fill="none" stroke="var(--amber)" />
            <text x={104} y={4} fontSize={10} fill="var(--violet)">A</text>
            <text x={104 * Math.cos(rad)} y={-104 * Math.sin(rad)} fontSize={10} fill="var(--cyan)">B</text>
          </svg>
          <div className="mt-2 text-center">
            <div className="font-display text-3xl font-bold text-violet">{c.similarity.toFixed(3)}</div>
            <div className="text-xs text-muted">cosine · angle {angle.toFixed(1)}°</div>
          </div>
          {c.zeroVector && <Callout kind="warning">One text has no tokens, so its vector is all zeros. Cosine is undefined; the engine returns 0.</Callout>}
        </Card>
        <div className="flex flex-col gap-2">
          <MatrixView data={[c.a, c.b, c.a.map((x, i) => x * c.b[i])]} rowLabels={['A', 'B', 'A·B']} colLabels={c.vocabulary} digits={mode === 'count' ? 0 : 3} positiveOnly />
          <Tex block tex={`\\cos(A,B) = \\frac{A\\cdot B}{\\|A\\|\\,\\|B\\|} = \\frac{${c.dot.toFixed(3)}}{${c.normA.toFixed(3)} \\times ${c.normB.toFixed(3)}} = ${c.similarity.toFixed(3)}`} />
          <Callout kind="warning" title="Lexical, not semantic">
            Bag-of-words cosine only rewards shared words. "The film was great" and "The movie was excellent" mean nearly the same thing but share only "the" and "was". Compare with sentence embeddings in Module 17.
          </Callout>
        </div>
      </div>
    </div>
  );
}

function NgramAnalysis() {
  const [text, setText] = useState('not good at all, the service was not good');
  const toks = basicTokens(text);
  const sets = [1, 2, 3].map((n) => ngrams(toks, n));
  const a = 'the movie was not good';
  const b = 'the movie was good not';
  const uniSim = cosine(...vecPair(ngrams(basicTokens(a), 1), ngrams(basicTokens(b), 1)));
  const biSim = cosine(...vecPair(ngrams(basicTokens(a), 2), ngrams(basicTokens(b), 2)));
  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <Card title="N-grams capture local word order">
        <TextArea value={text} onChange={setText} rows={2} maxLength={400} />
        {sets.map((s, i) => (
          <div key={i} className="mt-2">
            <Badge tone={(['violet', 'cyan', 'emerald'] as const)[i]}>{i + 1}-grams ({s.length})</Badge>
            <div className="mt-1 flex flex-wrap gap-1">
              {s.map((g, j) => (
                <TokenChip key={j}>{g}</TokenChip>
              ))}
            </div>
          </div>
        ))}
      </Card>
      <Card title="Word order blindness, measured">
        <p className="font-mono text-sm">A: {a}</p>
        <p className="font-mono text-sm">B: {b}</p>
        <div className="mt-3 grid grid-cols-2 gap-2">
          <Stat label="Unigram cosine" value={uniSim.toFixed(3)} tone="coral" sub="identical bags" />
          <Stat label="Bigram cosine" value={biSim.toFixed(3)} tone="emerald" sub="order now matters" />
        </div>
        <p className="mt-3 text-sm text-muted">With unigrams the two sentences are indistinguishable. Bigrams such as "not good" restore some word order, at the cost of a much larger and sparser vocabulary.</p>
        <SourceLabel kind="computed" />
      </Card>
    </div>
  );
}

function vecPair(a: string[], b: string[]): [number[], number[]] {
  const vocab = [...new Set([...a, ...b])];
  const count = (xs: string[]) => vocab.map((v) => xs.filter((x) => x === v).length);
  return [count(a), count(b)];
}

export default function TextRepresentation() {
  const theater = useMemo(() => bowTrace(DOCS), []);
  const render = (s: TraceStep<BowState>) => <BowView s={s.current} />;
  return (
    <ModulePage
      slug="text-representation"
      watch={<ConceptTheater title="Building a Bag-of-Words matrix" subtitle="Vocabulary first, then counts document by document" trace={theater} render={render} badge={<SourceLabel kind="computed" />} />}
      experiments={[
        { id: 'bow', title: 'Bag-of-Words & one-hot', description: 'Edit documents, n-gram range and stop words.', node: <BowExperiment /> },
        { id: 'tfidf', title: 'TF-IDF calculator', description: 'Every weight with its substituted formula.', node: <TfidfExperiment /> },
        { id: 'cosine', title: 'Cosine similarity', description: 'Vectors, dot products and the angle between them.', node: <CosineExperiment /> },
      ]}
      code={
        <CodeStudio
          trace={theater}
          render={render}
          code={{
            pseudocode: `tokens ← [tokenize(d) for d in docs]\nvocab ← sorted(unique(all tokens))\nM ← zeros(len(docs), len(vocab))\nfor i, doc in enumerate(tokens):\n    for t in doc:\n        M[i][index(t)] += 1\nreturn vocab, M`,
            python: `from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer\n\ndocs = ${JSON.stringify(DOCS)}\nbow = CountVectorizer()\nX = bow.fit_transform(docs)\nprint(bow.get_feature_names_out())\nprint(X.toarray())\n\ntfidf = TfidfVectorizer()          # smooth idf + L2 norm by default\nprint(tfidf.fit_transform(docs).toarray().round(3))`,
            formulas: [
              { label: 'Smooth IDF (scikit-learn)', tex: '\\text{idf}(t) = \\ln\\frac{1+N}{1+\\text{df}(t)} + 1' },
              { label: 'TF-IDF', tex: 'w_{t,d} = \\text{tf}(t,d)\\cdot\\text{idf}(t)' },
              { label: 'Cosine similarity', tex: '\\cos(\\mathbf a,\\mathbf b) = \\frac{\\sum_i a_i b_i}{\\sqrt{\\sum_i a_i^2}\\sqrt{\\sum_i b_i^2}}' },
            ],
            dependencies: 'scikit-learn',
          }}
        />
      }
      analyze={<NgramAnalysis />}
    />
  );
}
