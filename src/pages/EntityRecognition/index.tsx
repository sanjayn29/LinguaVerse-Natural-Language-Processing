import { useMemo, useState, type ReactNode } from 'react';
import { ModulePage } from '../../components/common/ModulePage';
import { ConceptTheater } from '../../components/concept-theater/ConceptTheater';
import { CodeStudio } from '../../components/code-editor/CodeStudio';
import { Badge, Button, Callout, Card, Select, SourceLabel, Stat, TextArea, cx } from '../../components/common/ui';
import { ModelLoader, useModelReady } from '../../components/common/ModelLoader';
import { makeTracer, type TraceStep } from '../../types/trace';
import { ruleBasedNER, bioTags, entityMetrics, locateEntities } from '../../engines/linguistics/ner';
import { NER_EXAMPLES, type EntityType } from '../../datasets';
import { downloadJSON } from '../../utils/export';
import { useDebounced, useModelRunner } from '../shared';

const TYPES: EntityType[] = ['PERSON', 'ORG', 'LOC', 'DATE', 'TIME', 'MONEY', 'PERCENT'];
const COLORS: Record<string, string> = { PERSON: 'var(--violet)', PER: 'var(--violet)', ORG: 'var(--cyan)', LOC: 'var(--emerald)', DATE: 'var(--amber)', TIME: 'var(--amber)', MONEY: 'var(--coral)', PERCENT: 'var(--coral)', MISC: 'var(--muted)' };

type Span = { start: number; end: number; type: string; rule?: string; score?: number };

export function HighlightedText({ text, spans, active }: { text: string; spans: Span[]; active?: number }) {
  const sorted = [...spans].sort((a, b) => a.start - b.start);
  const parts: ReactNode[] = [];
  let pos = 0;
  sorted.forEach((s, i) => {
    if (s.start < pos) return;
    parts.push(<span key={`t${i}`}>{text.slice(pos, s.start)}</span>);
    parts.push(
      <mark key={`m${i}`} title={s.rule ?? (s.score !== undefined ? `score ${s.score.toFixed(3)}` : s.type)} className={cx('rounded px-1 py-0.5 text-fg', active === i && 'ring-2 ring-cyan')} style={{ background: `color-mix(in srgb, ${COLORS[s.type] ?? 'var(--muted)'} 28%, transparent)` }}>
        {text.slice(s.start, s.end)}
        <sup className="ml-1 font-mono text-[9px] font-bold" style={{ color: COLORS[s.type] }}>
          {s.type}
        </sup>
      </mark>,
    );
    pos = s.end;
  });
  parts.push(<span key="end">{text.slice(pos)}</span>);
  return <p className="text-lg leading-loose">{parts}</p>;
}

function BIOView({ text, spans }: { text: string; spans: Span[] }) {
  const tags = bioTags(text, spans.map((s) => ({ ...s, type: s.type as EntityType })));
  return (
    <div className="flex flex-wrap gap-1">
      {tags.map((t, i) => (
        <div key={i} className="flex flex-col items-center rounded-lg border border-line bg-card2 px-1.5 py-1">
          <span className="text-sm">{t.token}</span>
          <span className="font-mono text-[10px] font-semibold" style={{ color: t.tag === 'O' ? 'var(--muted)' : COLORS[t.tag.slice(2)] }}>
            {t.tag}
          </span>
        </div>
      ))}
    </div>
  );
}

interface NerState {
  text: string;
  spans: Span[];
  active?: number;
  bio?: boolean;
}

function nerTrace(text: string): TraceStep<NerState>[] {
  const ents = ruleBasedNER(text);
  const t = makeTracer<NerState>();
  t.push({ title: 'Input', current: { text, spans: [] }, explanation: 'Rule-based NER scans the text with patterns (dates, money, times) and gazetteers (lists of known names).', codeLine: 1 });
  ents.forEach((e, i) =>
    t.push({
      title: `${e.type}: ${e.text}`,
      current: { text, spans: ents.slice(0, i + 1), active: i },
      explanation: `"${e.text}" matched the ${e.rule} rule → ${e.type} (characters ${e.start}–${e.end}).`,
      codeLine: e.rule.includes('gazetteer') ? 3 : 2,
      decision: e.rule,
      variables: { text: e.text, type: e.type, start: e.start, end: e.end },
    }),
  );
  t.push({ title: 'Resolve overlaps', current: { text, spans: ents }, explanation: 'When two rules match overlapping text, the higher-priority rule wins; among equal priority, the longer span wins.', codeLine: 4 });
  t.push({ title: 'BIO tags', current: { text, spans: ents, bio: true }, explanation: 'Sequence-labelling models use BIO tags: B- begins an entity, I- continues it, O is outside any entity. This turns NER into one label per token.', codeLine: 5 });
  return t.steps;
}

function NerView({ s }: { s: NerState }) {
  return (
    <div className="flex flex-col gap-3">
      <HighlightedText text={s.text} spans={s.spans} active={s.active} />
      {s.bio && <BIOView text={s.text} spans={s.spans} />}
    </div>
  );
}

function HighlighterExperiment() {
  const [text, setText] = useState('On 5 June 2024, Dr. Kavya Rao of Anna University met Microsoft engineers in Chennai at 3:30 pm to discuss a ₹2 crore grant, a 15% increase.');
  const deb = useDebounced(text);
  const ents = useMemo(() => ruleBasedNER(deb), [deb]);
  const ready = useModelReady('ner');
  const model = useModelRunner<Array<{ entity: string; score: number; word: string; start?: number | null; end?: number | null; index: number }>>('ner');
  const modelSpans = useMemo(() => {
    if (!model.result) return [];
    // merge B-/I- word pieces into spans; locate by searching the word in the text when offsets are absent
    const spans: Span[] = [];
    let from = 0;
    for (const r of model.result) {
      const type = r.entity.replace(/^[BI]-/, '');
      const word = r.word.replace(/^##/, '');
      const idx = deb.indexOf(word, r.word.startsWith('##') ? Math.max(0, from - 1) : from);
      if (idx < 0) continue;
      const last = spans.at(-1);
      if (last && last.type === type && (r.entity.startsWith('I-') || r.word.startsWith('##')) && idx - last.end <= 1) {
        last.end = idx + word.length;
        last.score = Math.min(last.score ?? 1, r.score);
      } else spans.push({ start: idx, end: idx + word.length, type, score: r.score });
      from = idx + word.length;
    }
    return spans;
  }, [model.result, deb]);
  return (
    <div className="flex flex-col gap-3">
      <TextArea value={text} onChange={setText} rows={3} label="Text" maxLength={3000} />
      <div className="flex flex-wrap gap-1">
        {NER_EXAMPLES.map((e, i) => (
          <Button key={i} size="sm" variant="ghost" onClick={() => setText(e.text)}>
            Example {i + 1}
          </Button>
        ))}
      </div>
      <Card title="Rule-based NER" actions={<SourceLabel kind="computed">regex + gazetteers</SourceLabel>}>
        <HighlightedText text={deb} spans={ents} />
        <div className="mt-2 flex flex-wrap gap-1">
          {ents.map((e, i) => (
            <Badge key={i}>
              {e.type}: {e.text} <span className="opacity-60">({e.rule})</span>
            </Badge>
          ))}
        </div>
        <div className="mt-3">
          <BIOView text={deb} spans={ents} />
        </div>
        <Button size="sm" className="mt-2" onClick={() => downloadJSON({ text: deb, entities: ents }, 'entities.json')}>Export JSON</Button>
      </Card>
      <Card title="Pretrained BERT NER (optional)">
        <ModelLoader id="ner" />
        {ready && (
          <Button className="mt-2" size="sm" variant="primary" disabled={model.busy} onClick={() => model.run(deb)}>
            {model.busy ? 'Running…' : 'Run model'}
          </Button>
        )}
        {model.error && <Callout kind="error">{model.error}</Callout>}
        {model.result && (
          <div className="mt-2">
            <SourceLabel kind="model">CoNLL-2003 labels: PER, ORG, LOC, MISC · {model.ms.toFixed(0)} ms</SourceLabel>
            <HighlightedText text={deb} spans={modelSpans} />
            <p className="text-xs text-muted">Hover to see each token's softmax score. This model was trained on news text, has no DATE or MONEY classes, and may miss Indian names that were rare in its training data.</p>
          </div>
        )}
      </Card>
    </div>
  );
}

function AnnotationExperiment() {
  const [ei, setEi] = useState(0);
  const ex = NER_EXAMPLES[ei];
  const tokens = useMemo(() => bioTags(ex.text, []), [ex.text]);
  const [gold, setGold] = useState<Span[]>([]);
  const [sel, setSel] = useState<[number, number] | null>(null);
  const [type, setType] = useState<EntityType>('PERSON');
  const pred = useMemo(() => ruleBasedNER(ex.text), [ex.text]);
  const metrics = entityMetrics(gold.map((g) => ({ ...g, type: g.type as EntityType })), pred);
  const reference = useMemo(() => locateEntities(ex.text, ex.entities), [ex]);
  const clickToken = (i: number) => setSel((s) => (!s ? [i, i] : s[0] === s[1] && i >= s[0] ? [s[0], i] : [i, i]));
  const add = () => {
    if (!sel) return;
    const start = tokens[sel[0]].start;
    const end = tokens[sel[1]].end;
    setGold((g) => [...g.filter((x) => x.end <= start || x.start >= end), { start, end, type }]);
    setSel(null);
  };
  return (
    <div className="flex flex-col gap-3">
      <Select<number> label="Sentence" value={ei} onChange={(v) => { setEi(v); setGold([]); setSel(null); }} options={NER_EXAMPLES.map((e, i) => ({ value: i, label: e.text }))} />
      <p className="text-sm text-muted">Click a first and a last token to select a span, choose a type, and press <strong>Add</strong>. Your annotations become the gold standard that the rule-based system is scored against.</p>
      <div className="flex flex-wrap gap-1">
        {tokens.map((t, i) => {
          const inSel = sel && i >= sel[0] && i <= sel[1];
          const g = gold.find((x) => t.start >= x.start && t.end <= x.end);
          return (
            <button key={i} onClick={() => clickToken(i)} className={cx('rounded-lg border px-2 py-1 text-sm', inSel ? 'border-cyan bg-cyan/15' : g ? 'border-transparent' : 'border-line bg-card2')} style={g ? { background: `color-mix(in srgb, ${COLORS[g.type]} 28%, transparent)` } : undefined}>
              {t.token}
              {g && <sup className="ml-0.5 text-[9px]">{g.type}</sup>}
            </button>
          );
        })}
      </div>
      <div className="flex flex-wrap items-end gap-2">
        <Select<EntityType> label="Type" value={type} onChange={setType} options={TYPES.map((t) => ({ value: t, label: t }))} />
        <Button variant="primary" onClick={add} disabled={!sel}>Add</Button>
        <Button onClick={() => setGold([])}>Clear</Button>
        <Button variant="ghost" onClick={() => setGold(reference)}>Load reference annotation</Button>
      </div>
      <div className="grid grid-cols-3 gap-2">
        <Stat label="Precision" value={metrics.precision.toFixed(3)} sub={`${metrics.tp} TP · ${metrics.fp} FP`} />
        <Stat label="Recall" value={metrics.recall.toFixed(3)} tone="cyan" sub={`${metrics.fn} FN`} />
        <Stat label="F1 (exact span + type)" value={metrics.f1.toFixed(3)} tone="emerald" />
      </div>
      <Card title="System prediction (rule-based)">
        <HighlightedText text={ex.text} spans={pred} />
      </Card>
    </div>
  );
}

function CorpusAnalysis() {
  const rows = NER_EXAMPLES.map((ex) => {
    const gold = locateEntities(ex.text, ex.entities);
    const pred = ruleBasedNER(ex.text);
    return { ex, gold, pred, m: entityMetrics(gold, pred) };
  });
  const tp = rows.reduce((a, r) => a + r.m.tp, 0);
  const fp = rows.reduce((a, r) => a + r.m.fp, 0);
  const fn = rows.reduce((a, r) => a + r.m.fn, 0);
  const p = tp + fp ? tp / (tp + fp) : 0;
  const r = tp + fn ? tp / (tp + fn) : 0;
  const f1 = p + r ? (2 * p * r) / (p + r) : 0;
  return (
    <div className="flex flex-col gap-4">
      <div className="grid grid-cols-3 gap-2">
        <Stat label="Micro precision" value={p.toFixed(3)} />
        <Stat label="Micro recall" value={r.toFixed(3)} tone="cyan" />
        <Stat label="Micro F1" value={f1.toFixed(3)} tone="emerald" />
      </div>
      {rows.map((row, i) => (
        <Card key={i} title={`Sentence ${i + 1}`} actions={<Badge tone={row.m.f1 === 1 ? 'emerald' : 'amber'}>F1 {row.m.f1.toFixed(2)}</Badge>}>
          <div className="text-xs text-muted">Gold</div>
          <HighlightedText text={row.ex.text} spans={row.gold} />
          <div className="text-xs text-muted">Predicted</div>
          <HighlightedText text={row.ex.text} spans={row.pred} />
        </Card>
      ))}
      <Callout kind="info">These {rows.length} sentences were written while the rules were developed, so this score is optimistic. On unseen text, rule systems miss names absent from their gazetteers. Strict span + type matching (CoNLL style) also gives no credit for partial overlaps such as "Mehta" vs "Arjun Mehta".</Callout>
    </div>
  );
}

export default function EntityRecognition() {
  const theater = useMemo(() => nerTrace(NER_EXAMPLES[0].text), []);
  const codeTrace = useMemo(() => nerTrace(NER_EXAMPLES[1].text), []);
  const render = (s: TraceStep<NerState>) => <NerView s={s.current} />;
  return (
    <ModulePage
      slug="ner"
      watch={<ConceptTheater title="Finding entities with rules" subtitle={NER_EXAMPLES[0].text} trace={theater} render={render} badge={<SourceLabel kind="computed" />} />}
      experiments={[
        { id: 'highlight', title: 'Entity highlighter', description: 'Rule-based vs optional pretrained BERT NER.', node: <HighlighterExperiment /> },
        { id: 'annotate', title: 'Annotate & evaluate', description: 'Create gold labels and score the system.', node: <AnnotationExperiment /> },
      ]}
      code={
        <CodeStudio
          trace={codeTrace}
          render={render}
          code={{
            pseudocode: `candidates ← []\nfor each regex rule (MONEY, PERCENT, TIME, DATE, PERSON-title, ORG-suffix): add matches\nfor each gazetteer (ORG, LOC, PERSON first names): add exact matches\nsort by rule priority, then span length; drop overlapping lower-priority spans\nconvert spans to BIO tags per token`,
            python: `import spacy\n\nnlp = spacy.load("en_core_web_sm")\ndoc = nlp("${NER_EXAMPLES[1].text}")\nfor ent in doc.ents:\n    print(ent.text, ent.label_, ent.start_char, ent.end_char)\nprint([(t.text, t.ent_iob_ + ("-" + t.ent_type_ if t.ent_type_ else "")) for t in doc])`,
            formulas: [{ label: 'Entity-level F1', tex: 'F_1 = \\frac{2PR}{P+R},\\ P = \\frac{TP}{TP+FP},\\ R = \\frac{TP}{TP+FN}' }],
            dependencies: 'spacy + en_core_web_sm',
          }}
        />
      }
      analyze={<CorpusAnalysis />}
    />
  );
}

