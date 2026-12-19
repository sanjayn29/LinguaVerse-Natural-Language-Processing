import { useMemo, useState } from 'react';
import { ModulePage } from '../../components/common/ModulePage';
import { ConceptTheater } from '../../components/concept-theater/ConceptTheater';
import { CodeStudio } from '../../components/code-editor/CodeStudio';
import { Badge, Callout, Card, Select, SourceLabel, TextArea, cx } from '../../components/common/ui';
import { makeTracer, type TraceStep } from '../../types/trace';
import { posTag, npChunks, UPOS_INFO, CURATED_PARSES, DEPREL_INFO, validateParse, type DepToken, type UPOS } from '../../engines/linguistics';
import { useDebounced } from '../shared';

/* ---------- Dependency arc diagram (SVG) ---------- */

export function DependencyArcs({ tokens, arcs, highlight }: { tokens: DepToken[]; arcs?: number[]; highlight?: number }) {
  const W = 92;
  const width = tokens.length * W + 20;
  const shown = tokens.filter((t) => arcs === undefined || arcs.includes(t.id));
  const maxSpan = Math.max(1, ...shown.map((t) => (t.head ? Math.abs(t.head - t.id) : 1)));
  const height = 50 + maxSpan * 26;
  const x = (id: number) => 10 + (id - 1) * W + W / 2;
  const base = height - 38;
  return (
    <div className="overflow-x-auto scrollbar-thin">
      <svg width={width} height={height + 10} role="img" aria-label="Dependency parse diagram">
        <defs>
          <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 0 L 10 5 L 0 10 z" fill="var(--violet)" />
          </marker>
        </defs>
        {shown.map((t) => {
          if (t.head === 0) {
            return (
              <g key={t.id}>
                <line x1={x(t.id)} y1={8} x2={x(t.id)} y2={base - 6} stroke="var(--emerald)" strokeWidth={1.5} markerEnd="url(#arrow)" />
                <text x={x(t.id) + 4} y={16} fontSize={11} fill="var(--emerald)">root</text>
              </g>
            );
          }
          const x1 = x(t.head);
          const x2 = x(t.id);
          const h = Math.abs(t.head - t.id) * 26;
          const on = highlight === t.id;
          return (
            <g key={t.id}>
              <path d={`M ${x1} ${base - 6} C ${x1} ${base - 6 - h}, ${x2} ${base - 6 - h}, ${x2} ${base - 8}`} fill="none" stroke={on ? 'var(--cyan)' : 'var(--violet)'} strokeWidth={on ? 2.5 : 1.5} markerEnd="url(#arrow)" opacity={on || highlight === undefined ? 1 : 0.6} />
              <text x={(x1 + x2) / 2} y={base - 6 - h * 0.75 - 3} fontSize={11} textAnchor="middle" fill={on ? 'var(--cyan)' : 'var(--fg)'}>
                <title>{DEPREL_INFO[t.deprel] ?? t.deprel}</title>
                {t.deprel}
              </text>
            </g>
          );
        })}
        {tokens.map((t) => (
          <g key={t.id} opacity={arcs === undefined || arcs.includes(t.id) || tokens.some((d) => arcs.includes(d.id) && d.head === t.id) ? 1 : 0.35}>
            <text x={x(t.id)} y={base + 12} fontSize={14} textAnchor="middle" fill="var(--fg)" fontWeight={600}>{t.form}</text>
            <text x={x(t.id)} y={base + 28} fontSize={10} textAnchor="middle" fill={UPOS_INFO[t.upos].color}>{t.upos}</text>
          </g>
        ))}
      </svg>
    </div>
  );
}

interface DepState {
  parse: number;
  arcs: number[];
  active?: number;
}

function parseTrace(pi: number): TraceStep<DepState>[] {
  const p = CURATED_PARSES[pi];
  const t = makeTracer<DepState>();
  t.push({ title: 'Sentence', current: { parse: pi, arcs: [] }, explanation: `"${p.sentence}" — a dependency parse links every word to the word it depends on (its head).`, codeLine: 1 });
  const root = p.tokens.find((x) => x.head === 0)!;
  t.push({ title: `Root: ${root.form}`, current: { parse: pi, arcs: [root.id], active: root.id }, explanation: `"${root.form}" is the root — usually the main verb. Every other word hangs off it directly or indirectly.`, codeLine: 2, decision: 'root' });
  const arcs = [root.id];
  for (const tok of p.tokens) {
    if (tok.head === 0) continue;
    arcs.push(tok.id);
    const head = p.tokens[tok.head - 1];
    t.push({
      title: `${tok.form} ← ${tok.deprel}`,
      current: { parse: pi, arcs: [...arcs], active: tok.id },
      explanation: `"${tok.form}" (${tok.upos}) attaches to "${head.form}" with relation "${tok.deprel}": ${DEPREL_INFO[tok.deprel] ?? 'see the UD documentation'}.`,
      codeLine: 3,
      variables: { dependent: tok.form, head: head.form, relation: tok.deprel },
    });
  }
  t.push({ title: 'Complete tree', current: { parse: pi, arcs: p.tokens.map((x) => x.id) }, explanation: `${p.tokens.length} tokens, ${p.tokens.length - 1} arcs, exactly one root. ${p.note ?? ''}`, codeLine: 4 });
  return t.steps;
}

function DepView({ s }: { s: DepState }) {
  const p = CURATED_PARSES[s.parse];
  return <DependencyArcs tokens={p.tokens} arcs={s.arcs} highlight={s.active} />;
}

/* ---------- POS tagging ---------- */

function TaggedSentence({ tagged, chunks, active }: { tagged: ReturnType<typeof posTag>; chunks?: ReturnType<typeof npChunks>; active?: number }) {
  const inChunk = (i: number) => chunks?.some((c) => i >= c.start && i < c.end);
  return (
    <div className="flex flex-wrap gap-1.5">
      {tagged.map((t, i) => (
        <div key={i} className={cx('flex flex-col items-center rounded-lg border px-2 py-1 transition', active === i ? 'border-cyan bg-cyan/10' : inChunk(i) ? 'border-violet/60 bg-violet/5' : 'border-line bg-card2')} title={t.rule}>
          <span className="font-medium">{t.token}</span>
          <span className="font-mono text-[10px] font-semibold" style={{ color: UPOS_INFO[t.tag].color }}>
            {t.tag}
          </span>
        </div>
      ))}
    </div>
  );
}

function posTrace(sentence: string): TraceStep<{ tagged: ReturnType<typeof posTag>; active: number }>[] {
  const tagged = posTag(sentence);
  const t = makeTracer<{ tagged: ReturnType<typeof posTag>; active: number }>();
  tagged.forEach((x, i) =>
    t.push({
      title: `${x.token} → ${x.tag}`,
      current: { tagged: tagged.slice(0, i + 1), active: i },
      explanation: `"${x.token}" tagged ${x.tag} (${UPOS_INFO[x.tag].name}) because: ${x.rule}.`,
      codeLine: x.rule.includes('lexicon') ? 3 : x.rule.includes('suffix') ? 5 : x.rule.includes('context') ? 7 : 8,
      decision: x.rule,
    }),
  );
  return t.steps;
}

function POSExperiment() {
  const [text, setText] = useState('The quick brown fox quickly jumped over two lazy dogs in Chennai.');
  const deb = useDebounced(text);
  const tagged = useMemo(() => posTag(deb), [deb]);
  const chunks = useMemo(() => npChunks(tagged), [tagged]);
  const counts = tagged.reduce<Record<string, number>>((a, t) => ({ ...a, [t.tag]: (a[t.tag] ?? 0) + 1 }), {});
  return (
    <div className="flex flex-col gap-3">
      <TextArea value={text} onChange={setText} rows={2} label="Sentence" maxLength={600} />
      <div className="flex flex-wrap gap-2">
        <SourceLabel kind="computed">rule-based tagger (lexicon + suffix + context rules)</SourceLabel>
      </div>
      <TaggedSentence tagged={tagged} chunks={chunks} />
      <p className="text-xs text-muted">Hover a token to see which rule assigned its tag. Purple borders mark noun-phrase chunks (DET? ADJ* NOUN+).</p>
      <Card title="Noun phrase chunks">
        <div className="flex flex-wrap gap-2">
          {chunks.length ? chunks.map((c, i) => <Badge key={i} tone="violet">[NP {c.text}]</Badge>) : <span className="text-sm text-muted">None found</span>}
        </div>
      </Card>
      <Card title="Tag legend (Universal Dependencies UPOS)">
        <div className="grid gap-1.5 sm:grid-cols-2 lg:grid-cols-3">
          {(Object.keys(UPOS_INFO) as UPOS[]).map((k) => (
            <div key={k} className="flex items-start gap-2 text-xs">
              <span className="w-12 shrink-0 font-mono font-semibold" style={{ color: UPOS_INFO[k].color }}>{k}</span>
              <span>
                {UPOS_INFO[k].name} <span className="text-muted">— {UPOS_INFO[k].role}</span>
                {counts[k] ? <Badge className="ml-1">{counts[k]}</Badge> : null}
              </span>
            </div>
          ))}
        </div>
      </Card>
      <Callout kind="warning" title="Limits of a rule-based tagger">
        Try "I can can a can" or "Time flies like an arrow". Words with several possible tags are resolved by a few context rules, and unknown words default to NOUN. Statistical taggers (HMM, CRF) and neural taggers reach about 97% accuracy on standard English benchmarks because they learn from annotated corpora.
      </Callout>
    </div>
  );
}

function DependencyExperiment() {
  const [pi, setPi] = useState(0);
  const p = CURATED_PARSES[pi];
  const errors = validateParse(p.tokens);
  const [hl, setHl] = useState<number | undefined>();
  return (
    <div className="flex flex-col gap-3">
      <Select<number> label="Sentence" value={pi} onChange={(v) => { setPi(v); setHl(undefined); }} options={CURATED_PARSES.map((c, i) => ({ value: i, label: c.sentence + (c.note ? ' — ' + c.note.split(':')[0] : '') }))} />
      <div className="flex flex-wrap gap-2">
        <SourceLabel kind="curated">hand-annotated in Universal Dependencies style</SourceLabel>
        <Badge tone={errors.length ? 'coral' : 'emerald'}>{errors.length ? `${errors.length} validation error(s)` : 'Valid tree: one root, no cycles'}</Badge>
      </div>
      {p.note && <Callout kind="info">{p.note}</Callout>}
      <Card>
        <DependencyArcs tokens={p.tokens} highlight={hl} />
      </Card>
      <div className="overflow-auto">
        <table className="w-full min-w-[30rem] text-sm">
          <thead className="text-left text-xs text-muted">
            <tr>
              <th className="p-1.5">ID</th>
              <th className="p-1.5">Form</th>
              <th className="p-1.5">UPOS</th>
              <th className="p-1.5">Head</th>
              <th className="p-1.5">Relation</th>
              <th className="p-1.5">Meaning</th>
            </tr>
          </thead>
          <tbody>
            {p.tokens.map((t) => (
              <tr key={t.id} className={cx('cursor-pointer border-t border-line', hl === t.id && 'bg-cyan/10')} onClick={() => setHl(t.id)}>
                <td className="p-1.5 font-mono">{t.id}</td>
                <td className="p-1.5 font-medium">{t.form}</td>
                <td className="p-1.5 font-mono" style={{ color: UPOS_INFO[t.upos].color }}>{t.upos}</td>
                <td className="p-1.5 font-mono">{t.head === 0 ? 'ROOT' : `${t.head} (${p.tokens[t.head - 1].form})`}</td>
                <td className="p-1.5 font-mono text-violet">{t.deprel}</td>
                <td className="p-1.5 text-xs text-muted">{DEPREL_INFO[t.deprel] ?? ''}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="text-xs text-muted">These parses are curated examples, not output of a parser running in your browser. Writing an accurate dependency parser needs a trained model; spaCy and Stanza are good options for running one locally.</p>
    </div>
  );
}

function AttachmentAnalysis() {
  const a = CURATED_PARSES.find((c) => c.id === 'telescope-instrument');
  const b = CURATED_PARSES.find((c) => c.id === 'telescope-possession');
  return (
    <div className="flex flex-col gap-4">
      <Card title="Same words, two trees: prepositional-phrase attachment" subtitle="Compare where 'telescope' attaches">
        {a && (
          <div className="mb-4">
            <Badge tone="violet">{a.note}</Badge>
            <DependencyArcs tokens={a.tokens} highlight={a.tokens.find((t) => t.form === 'telescope')?.id} />
          </div>
        )}
        {b && (
          <div>
            <Badge tone="cyan">{b.note}</Badge>
            <DependencyArcs tokens={b.tokens} highlight={b.tokens.find((t) => t.form === 'telescope')?.id} />
          </div>
        )}
        <p className="mt-2 text-sm text-muted">Both trees are grammatical. A parser has to choose one, usually using statistics about which attachment is more common for these words. That is why syntax alone cannot settle meaning.</p>
      </Card>
    </div>
  );
}

export default function LinguisticAnalysis() {
  const theater = useMemo(() => parseTrace(1), []);
  const codeTrace = useMemo(() => posTrace('The happy children quickly read two books.'), []);
  return (
    <ModulePage
      slug="linguistic-analysis"
      watch={<ConceptTheater title="Building a dependency tree" subtitle={CURATED_PARSES[1].sentence} trace={theater} render={(s) => <DepView s={s.current} />} badge={<SourceLabel kind="curated" />} />}
      experiments={[
        { id: 'pos', title: 'POS tagger & chunker', description: 'Tag your own sentence and see which rule fired.', node: <POSExperiment /> },
        { id: 'deps', title: 'Dependency explorer', description: 'Inspect curated UD parses arc by arc.', node: <DependencyExperiment /> },
      ]}
      code={
        <CodeStudio
          trace={codeTrace}
          render={(s) => <TaggedSentence tagged={s.current.tagged} active={s.current.active} />}
          code={{
            pseudocode: `for each token w in sentence:\n    if w is punctuation: tag ← PUNCT\n    elif w in LEXICON: tag ← LEXICON[w]\n    elif w is a number: tag ← NUM\n    elif suffix(w) in {-ly}: tag ← ADV  / {-ous,-ful,-ive}: ADJ / {-ing,-ed}: VERB\n    elif w is capitalised and not sentence-initial: tag ← PROPN\n    apply context rules (e.g. DET _ → NOUN/ADJ, "to" _ → VERB)\n    else: tag ← NOUN   # default for unknown words`,
            python: `import spacy\n\nnlp = spacy.load("en_core_web_sm")\ndoc = nlp("The happy children quickly read two books.")\nfor tok in doc:\n    print(f"{tok.text:10} {tok.pos_:6} {tok.dep_:8} head={tok.head.text}")\nprint([chunk.text for chunk in doc.noun_chunks])`,
            dependencies: 'spacy + en_core_web_sm',
          }}
        />
      }
      analyze={<AttachmentAnalysis />}
    />
  );
}
