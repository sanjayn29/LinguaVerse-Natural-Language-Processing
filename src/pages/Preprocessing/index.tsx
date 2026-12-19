import { useMemo, useState } from 'react';
import { ModulePage } from '../../components/common/ModulePage';
import { ConceptTheater } from '../../components/concept-theater/ConceptTheater';
import { CodeStudio } from '../../components/code-editor/CodeStudio';
import { Badge, Button, Callout, Card, Field, SourceLabel, Stat, TextArea, Toggle, inputCls } from '../../components/common/ui';
import { TokenChip, Bar } from '../../components/common/viz';
import type { TraceStep } from '../../types/trace';
import { runPreprocessing, OP_INFO, OP_ORDER, porterStem, lemmatize, STOP_WORDS, basicTokens, type PreprocessOp, type PreprocessState } from '../../engines/preprocessing';
import { CLASSIFICATION_DATASETS } from '../../datasets';
import { useDebounced, usePublishFact } from '../shared';
import { downloadCSV } from '../../utils/export';

const SAMPLE = `<p>I can't believe it!! The NEW phones were AMAZING 😍 — visit https://example.com for 50% off. The batteries are lasting longer than ever.</p>`;
const DEFAULT_OPS: PreprocessOp[] = ['unicode', 'html', 'url', 'contractions', 'emoji', 'lowercase', 'numbers', 'punctuation', 'whitespace', 'tokenize', 'stopwords', 'lemmatize'];

export function PreprocessView({ s }: { s: PreprocessState }) {
  if (!s.tokens) return <p className="whitespace-pre-wrap break-words rounded-lg bg-card2 p-3 font-mono text-sm leading-relaxed">{s.text || <span className="text-muted">(empty)</span>}</p>;
  const diff = s.diff ?? s.tokens.map((t) => ({ token: t, status: 'preserved' as const, from: undefined }));
  return (
    <div className="flex flex-col gap-2">
      <div className="flex flex-wrap gap-1.5">
        {diff.map((d, i) => (
          <TokenChip key={i} tone={d.status === 'removed' ? 'coral' : d.status === 'modified' ? 'amber' : 'emerald'} strike={d.status === 'removed'} title={d.from ? `${d.from} → ${d.token}` : d.status}>
            {d.from ? (
              <>
                <span className="opacity-60 line-through">{d.from}</span>&nbsp;{d.token}
              </>
            ) : (
              d.token
            )}
          </TokenChip>
        ))}
      </div>
      <div className="flex flex-wrap gap-2 text-xs text-muted">
        <span><span className="mr-1 inline-block h-2 w-2 rounded-full bg-emerald" />preserved</span>
        <span><span className="mr-1 inline-block h-2 w-2 rounded-full bg-amber" />modified</span>
        <span><span className="mr-1 inline-block h-2 w-2 rounded-full bg-coral" />removed</span>
      </div>
    </div>
  );
}

function PipelineExperiment() {
  const [text, setText] = useState(SAMPLE);
  const [ops, setOps] = useState<PreprocessOp[]>(DEFAULT_OPS);
  const [keepNeg, setKeepNeg] = useState(true);
  const [custom, setCustom] = useState('');
  const deb = useDebounced(text);
  const { trace, final } = useMemo(() => runPreprocessing(deb, { ops, keepNegations: keepNeg, customStopWords: custom.split(/[\s,]+/).filter(Boolean) }), [deb, ops, keepNeg, custom]);
  const removed = trace.flatMap((s) => s.current.diff?.filter((d) => d.status === 'removed').map((d) => d.token) ?? []);
  usePublishFact('removedTokens', removed.length ? `Removed by the current pipeline: ${[...new Set(removed)].slice(0, 12).join(', ')}. Stop words are high-frequency function words that carry little topical meaning${keepNeg ? '; negations were kept because they flip sentiment' : ''}.` : null);
  const toggle = (op: PreprocessOp) => setOps((o) => (o.includes(op) ? o.filter((x) => x !== op) : [...o, op]));
  return (
    <div className="grid gap-4 xl:grid-cols-[18rem_1fr]">
      <Card title="Pipeline steps" subtitle="Applied in this fixed order">
        <div className="flex flex-col gap-2">
          {OP_ORDER.map((op) => (
            <Toggle key={op} label={OP_INFO[op].label} checked={ops.includes(op)} onChange={() => toggle(op)} description={OP_INFO[op].description} />
          ))}
          <hr className="border-line" />
          <Toggle label="Keep negations" checked={keepNeg} onChange={setKeepNeg} description='Do not remove "not", "no", "never" as stop words.' />
          <Field label="Extra stop words" hint="Comma or space separated">
            <input className={inputCls} value={custom} onChange={(e) => setCustom(e.target.value)} placeholder="e.g. phone, new" />
          </Field>
          <div className="flex gap-2">
            <Button size="sm" onClick={() => setOps([...OP_ORDER].filter((o) => o !== 'stem'))}>All (lemma)</Button>
            <Button size="sm" onClick={() => setOps([])}>None</Button>
          </div>
        </div>
      </Card>
      <div className="flex flex-col gap-3">
        <TextArea value={text} onChange={setText} rows={3} label="Input text" maxLength={5000} />
        <div className="flex flex-wrap items-center gap-2">
          <SourceLabel kind="computed" />
          <Button size="sm" variant="ghost" onClick={() => setText(SAMPLE)}>Reset sample</Button>
        </div>
        <div className="flex flex-col gap-2">
          {trace.map((s, i) => (
            <div key={i} className="rounded-xl border border-line bg-card2/50 p-3">
              <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2">
                <span className="text-sm font-semibold">
                  {i}. {s.title}
                </span>
                {s.decision && <Badge tone={s.decision.startsWith('No change') ? 'neutral' : 'violet'}>{s.decision}</Badge>}
              </div>
              <PreprocessView s={s.current} />
            </div>
          ))}
        </div>
        <Card title="Final output">
          <code className="break-words font-mono text-sm">{final.tokens ? JSON.stringify(final.tokens) : JSON.stringify(final.text)}</code>
        </Card>
      </div>
    </div>
  );
}

const STEM_WORDS = 'studies studying studied running runs ran better best happily happiness university universal organization organs caring cares wolves geese mice feet children was were is computing computers relational generalization';

function StemLemmaExperiment() {
  const [words, setWords] = useState(STEM_WORDS);
  const rows = useMemo(
    () =>
      words
        .split(/\s+/)
        .filter((w) => /^\p{L}+$/u.test(w))
        .slice(0, 60)
        .map((w) => {
          const l = lemmatize(w);
          return { word: w, stem: porterStem(w.toLowerCase()), lemma: l.lemma, method: l.method, rule: l.rule ?? '' };
        }),
    [words],
  );
  const nonWords = rows.filter((r) => r.stem !== r.lemma).length;
  return (
    <div className="flex flex-col gap-3">
      <TextArea value={words} onChange={setWords} rows={2} label="Words (space separated)" maxLength={1000} />
      <Callout kind="info">
        Porter stemming applies ordered suffix-stripping rules without a dictionary, so it can produce non-words ("studi"). The lemmatizer here uses an irregular-forms dictionary plus suffix rules checked against a small lexicon. It does not do full part-of-speech-aware lemmatization like WordNet, so some outputs differ from NLTK.
      </Callout>
      <div className="overflow-auto">
        <table className="w-full min-w-[32rem] text-sm">
          <thead className="text-left text-xs text-muted">
            <tr>
              <th className="p-2">Word</th>
              <th className="p-2">Porter stem</th>
              <th className="p-2">Lemma</th>
              <th className="p-2">How the lemma was found</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i} className="border-t border-line">
                <td className="p-2 font-mono">{r.word}</td>
                <td className="p-2 font-mono text-amber">{r.stem}</td>
                <td className="p-2 font-mono text-emerald">{r.lemma}</td>
                <td className="p-2 text-xs text-muted">
                  {r.method}
                  {r.rule && ` · ${r.rule}`}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <Badge tone="amber">{nonWords} of {rows.length} words: stem ≠ lemma</Badge>
        <Button size="sm" onClick={() => downloadCSV([['word', 'stem', 'lemma', 'method'], ...rows.map((r) => [r.word, r.stem, r.lemma, r.method])], 'stem-vs-lemma.csv')}>
          Export CSV
        </Button>
      </div>
    </div>
  );
}

function VocabularyAnalysis() {
  const [dsId, setDsId] = useState(CLASSIFICATION_DATASETS[0].id);
  const ds = CLASSIFICATION_DATASETS.find((d) => d.id === dsId)!;
  const configs: Array<{ name: string; fn: (t: string) => string[] }> = [
    { name: 'Raw whitespace split', fn: (t) => t.split(/\s+/).filter(Boolean) },
    { name: '+ lowercase & punctuation removal', fn: (t) => basicTokens(t) },
    { name: '+ stop word removal', fn: (t) => basicTokens(t, true) },
    { name: '+ Porter stemming', fn: (t) => basicTokens(t, true).map((w) => porterStem(w)) },
    { name: '+ lemmatization (instead of stemming)', fn: (t) => basicTokens(t, true).map((w) => lemmatize(w).lemma) },
  ];
  const stats = configs.map((c) => {
    const toks = ds.texts.flatMap(c.fn);
    return { name: c.name, tokens: toks.length, vocab: new Set(toks).size };
  });
  const maxV = Math.max(...stats.map((s) => s.vocab));
  return (
    <Card title="How preprocessing shrinks the vocabulary" subtitle="Computed over every text in the selected built-in dataset" actions={<select aria-label="Dataset" className={inputCls} value={dsId} onChange={(e) => setDsId(e.target.value)}>{CLASSIFICATION_DATASETS.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}</select>}>
      <div className="mb-3 grid grid-cols-2 gap-2 sm:grid-cols-3">
        <Stat label="Documents" value={ds.texts.length} />
        <Stat label="Raw vocabulary" value={stats[0].vocab} tone="coral" />
        <Stat label="After stemming" value={stats[3].vocab} tone="emerald" sub={`${Math.round((1 - stats[3].vocab / stats[0].vocab) * 100)}% smaller`} />
      </div>
      <div className="flex flex-col gap-2">
        {stats.map((s) => (
          <Bar key={s.name} label={s.name} value={s.vocab} max={maxV} right={`${s.vocab} types · ${s.tokens} tokens`} tone="cyan" />
        ))}
      </div>
      <p className="mt-3 text-sm text-muted">
        A smaller vocabulary means fewer features and less sparsity, but every step also throws information away. Stop word removal deletes "not", which can flip sentiment; stemming merges "organization" and "organs". Whether it helps depends on the task. Module 08 lets you measure the effect on accuracy. The stop list has {STOP_WORDS.size} words.
      </p>
    </Card>
  );
}

export default function Preprocessing() {
  const theater = useMemo(() => runPreprocessing(SAMPLE, { ops: DEFAULT_OPS, keepNegations: true }).trace, []);
  const codeTrace = useMemo(() => runPreprocessing("They weren't running 3 tests!", { ops: ['contractions', 'lowercase', 'numbers', 'punctuation', 'whitespace', 'tokenize', 'stopwords', 'stem'], keepNegations: true }).trace, []);
  const render = (s: TraceStep<PreprocessState>) => (
    <div className="flex flex-col gap-3">
      {s.previous && (
        <div className="opacity-60">
          <div className="mb-1 text-xs text-muted">Before</div>
          <PreprocessView s={{ ...s.previous, diff: undefined }} />
        </div>
      )}
      <div>
        <div className="mb-1 text-xs text-muted">{s.previous ? 'After' : 'Input'}</div>
        <PreprocessView s={s.current} />
      </div>
    </div>
  );
  return (
    <ModulePage
      slug="preprocessing"
      watch={<ConceptTheater title="Text Transformation Pipeline" subtitle="Each step transforms the output of the previous one" trace={theater} render={render} badge={<SourceLabel kind="computed" />} />}
      experiments={[
        { id: 'pipeline', title: 'Pipeline builder', description: 'Toggle steps and watch every intermediate result.', node: <PipelineExperiment /> },
        { id: 'stem-lemma', title: 'Stemming vs lemmatization', description: 'Compare Porter stems with dictionary lemmas.', node: <StemLemmaExperiment /> },
      ]}
      code={
        <CodeStudio
          trace={codeTrace}
          render={render}
          code={{
            pseudocode: `state ← raw_text\nif unicode: state ← NFKC(state)\nif html: state ← strip_tags(state)\nif url: state ← replace_urls(state)\nif contractions: state ← expand(state)\nif emoji: state ← emoji_to_tags(state)\nif lowercase: state ← lower(state)\nif numbers: state ← replace_digits(state, "<num>")\nif punctuation: state ← remove_punct(state)\nif whitespace: state ← collapse_spaces(state)\ntokens ← tokenize(state)\ntokens ← [t for t in tokens if t ∉ STOP]\ntokens ← [porter_stem(t) for t in tokens]\ntokens ← [lemmatize(t) for t in tokens]\nreturn tokens`,
            python: `import re, unicodedata\nfrom nltk.corpus import stopwords\nfrom nltk.stem import PorterStemmer\n\nSTOP = set(stopwords.words("english")) - {"not", "no", "never"}\nstem = PorterStemmer().stem\n\ndef preprocess(text: str) -> list[str]:\n    text = unicodedata.normalize("NFKC", text)\n    text = re.sub(r"<[^>]+>", " ", text)\n    text = re.sub(r"https?://\\S+", " <url> ", text)\n    text = text.replace("n't", " not")\n    text = text.lower()\n    text = re.sub(r"\\d+", "<num>", text)\n    text = re.sub(r"[^\\w\\s<>']", " ", text)\n    tokens = text.split()\n    tokens = [t for t in tokens if t not in STOP]\n    return [stem(t) for t in tokens]\n\nprint(preprocess("They weren't running 3 tests!"))`,
            dependencies: 'nltk',
          }}
        />
      }
      analyze={<VocabularyAnalysis />}
    />
  );
}
