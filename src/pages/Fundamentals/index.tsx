import { useMemo, useState } from 'react';
import { ModulePage } from '../../components/common/ModulePage';
import { ConceptTheater } from '../../components/concept-theater/ConceptTheater';
import { CodeStudio } from '../../components/code-editor/CodeStudio';
import { Badge, Callout, Card, SourceLabel, TextArea, Tabs, cx } from '../../components/common/ui';
import { TokenChip } from '../../components/common/viz';
import { makeTracer, type TraceStep } from '../../types/trace';
import { AMBIGUITY_EXAMPLES, UPOS_INFO, posTag, npChunks } from '../../engines/linguistics';
import { ruleBasedNER } from '../../engines/linguistics/ner';
import { lexiconSentiment } from '../../engines/linguistics/sentiment';
import { charTokenize, sentenceTokenize, wordTokenize } from '../../engines/tokenization';
import { lemmatize, porterStem } from '../../engines/preprocessing';
import { useDebounced } from '../shared';

/* ---------- Levels of language analysis (all computed by the rule-based engines) ---------- */

interface LevelState {
  level: string;
  rows: Array<{ token: string; info: string; tone?: 'violet' | 'cyan' | 'emerald' | 'amber' | 'coral' | 'neutral' }>;
  note: string;
}

function levelsTrace(text: string): TraceStep<LevelState>[] {
  const t = makeTracer<LevelState>();
  const sentences = sentenceTokenize(text);
  const words = wordTokenize(text);
  const chars = charTokenize(text);
  t.push({
    title: 'Characters',
    current: { level: 'Orthography (characters)', rows: chars.slice(0, 60).map((c) => ({ token: c === ' ' ? '␣' : c, info: `U+${c.codePointAt(0)!.toString(16).toUpperCase().padStart(4, '0')}` })), note: `${chars.length} grapheme(s), ${sentences.length} sentence(s).` },
    explanation: 'To a computer, text starts as a sequence of characters (Unicode code points). Nothing here says where words begin, what they mean, or how they relate.',
    codeLine: 1,
    variables: { characters: chars.length, sentences: sentences.length },
  });
  t.push({
    title: 'Words',
    current: { level: 'Lexical (tokens)', rows: words.map((w) => ({ token: w, info: 'token' })), note: `${words.length} token(s) from the rule-based word tokenizer.` },
    explanation: 'Tokenization groups characters into words and punctuation. This is the first step where linguistic units appear.',
    codeLine: 2,
    variables: { tokens: words.length },
  });
  t.push({
    title: 'Morphology',
    current: {
      level: 'Morphology (word structure)',
      rows: words.filter((w) => /\p{L}/u.test(w)).map((w) => {
        const l = lemmatize(w);
        const s = porterStem(w.toLowerCase());
        return { token: w, info: `lemma: ${l.lemma} · stem: ${s}`, tone: l.lemma !== w.toLowerCase() ? 'amber' : 'neutral' };
      }),
      note: 'Highlighted words have an inflection: their dictionary form (lemma) differs from the surface form.',
    },
    explanation: 'Morphology studies how words are built from smaller meaningful parts. "reads" = read + -s; "children" is the irregular plural of "child".',
    codeLine: 3,
  });
  const tags = posTag(text);
  const chunks = npChunks(tags);
  t.push({
    title: 'Syntax',
    current: {
      level: 'Syntax (grammatical structure)',
      rows: tags.map((x) => ({ token: x.token, info: `${x.tag} · ${UPOS_INFO[x.tag].name}`, tone: x.tag === 'NOUN' || x.tag === 'PROPN' ? 'violet' : x.tag === 'VERB' || x.tag === 'AUX' ? 'cyan' : x.tag === 'ADJ' ? 'emerald' : 'neutral' })),
      note: chunks.length ? `Noun phrases: ${chunks.map((c) => `[${c.text}]`).join(' ')}` : 'No noun phrases found.',
    },
    explanation: 'Syntax assigns grammatical roles. Here a rule-based tagger labels parts of speech and groups determiner + adjectives + nouns into noun phrases.',
    codeLine: 4,
    variables: { nounPhrases: chunks.length },
  });
  const ents = ruleBasedNER(text);
  const sent = lexiconSentiment(text);
  t.push({
    title: 'Semantics',
    current: {
      level: 'Semantics (meaning)',
      rows: [...ents.map((e) => ({ token: e.text, info: `entity: ${e.type}`, tone: 'amber' as const })), ...sent.contributions.filter((c) => c.final !== 0).map((c) => ({ token: c.token, info: `polarity ${c.final > 0 ? '+' : ''}${c.final.toFixed(2)}`, tone: (c.final > 0 ? 'emerald' : 'coral') as 'emerald' | 'coral' }))],
      note: `Lexicon sentiment: ${sent.label} (compound ${sent.compound.toFixed(3)}). ${ents.length} rule-matched entit${ents.length === 1 ? 'y' : 'ies'}.`,
    },
    explanation: 'Semantics is about meaning: which real-world things are mentioned (entities) and what attitude is expressed (sentiment). These come from small rule sets and a lexicon, so they miss a lot.',
    codeLine: 5,
    variables: { entities: ents.length, compound: sent.compound },
  });
  t.push({
    title: 'Pragmatics',
    current: { level: 'Pragmatics & discourse (intent in context)', rows: [], note: 'Not computed: requires knowledge of speaker, situation and shared world knowledge.' },
    explanation: 'Pragmatics asks what the speaker means in context. "Can you pass the salt?" is a request, not a question about ability. No rule here can compute that reliably; it is why NLP needs context-aware models.',
    codeLine: 6,
  });
  return t.steps;
}

function LevelView({ s }: { s: LevelState }) {
  return (
    <div className="flex flex-col gap-3">
      <Badge tone="violet">{s.level}</Badge>
      <div className="flex flex-wrap gap-1.5">
        {s.rows.map((r, i) => (
          <div key={i} className="flex flex-col items-center gap-0.5">
            <TokenChip tone={r.tone ?? 'neutral'}>{r.token}</TokenChip>
            <span className="max-w-[9rem] truncate text-[10px] text-muted" title={r.info}>
              {r.info}
            </span>
          </div>
        ))}
      </div>
      <p className="text-sm text-muted">{s.note}</p>
    </div>
  );
}

/* ---------- Ambiguity theater ---------- */

interface AmbState {
  example: number;
  reading: number | null;
}

function ambiguityTrace(): TraceStep<AmbState>[] {
  const t = makeTracer<AmbState>();
  AMBIGUITY_EXAMPLES.forEach((ex, i) => {
    t.push({ title: `${ex.type.split(' ')[0]}: sentence`, current: { example: i, reading: null }, explanation: `"${ex.sentence}" — the span "${ex.ambiguousSpan}" can be read in more than one way (${ex.type}).`, activeTokens: [ex.ambiguousSpan] });
    ex.readings.forEach((r, j) =>
      t.push({ title: `${r.label}`, current: { example: i, reading: j }, decision: r.cue, explanation: `Reading ${j + 1} — ${r.label}: ${r.meaning} Cue: ${r.cue}.` }),
    );
  });
  return t.steps;
}

function AmbiguityView({ s }: { s: AmbState }) {
  const ex = AMBIGUITY_EXAMPLES[s.example];
  const idx = ex.sentence.indexOf(ex.ambiguousSpan.split(' … ')[0]);
  const span = ex.ambiguousSpan.includes(' … ') ? ex.ambiguousSpan.split(' … ')[0] : ex.ambiguousSpan;
  return (
    <div className="flex flex-col gap-4">
      <Badge tone="amber">{ex.type}</Badge>
      <p className="font-display text-xl sm:text-2xl">
        {idx >= 0 ? (
          <>
            {ex.sentence.slice(0, idx)}
            <mark className="rounded bg-amber/25 px-1 text-fg">{span}</mark>
            {ex.sentence.slice(idx + span.length)}
          </>
        ) : (
          ex.sentence
        )}
      </p>
      <div className="grid gap-2 sm:grid-cols-2">
        {ex.readings.map((r, j) => (
          <div key={r.label} className={cx('rounded-xl border p-3 transition', s.reading === j ? 'border-violet bg-violet/10' : 'border-line bg-card2 opacity-60')}>
            <div className="text-sm font-semibold">
              Reading {j + 1}: {r.label}
            </div>
            <p className="text-sm">{r.meaning}</p>
            <p className="mt-1 text-xs text-muted">{r.cue}</p>
          </div>
        ))}
      </div>
    </div>
  );
}

/* ---------- Experiments ---------- */

function LevelsExperiment() {
  const [text, setText] = useState('The children were reading books about Chennai and loved them.');
  const deb = useDebounced(text);
  const steps = useMemo(() => levelsTrace(deb), [deb]);
  return (
    <div className="flex flex-col gap-3">
      <TextArea value={text} onChange={setText} rows={2} label="Your sentence" maxLength={500} />
      <SourceLabel kind="computed">rule-based engines</SourceLabel>
      <div className="grid gap-3 lg:grid-cols-2">
        {steps.map((s) => (
          <Card key={s.title} title={s.current.level}>
            <LevelView s={s.current} />
          </Card>
        ))}
      </div>
    </div>
  );
}

const APPROACHES = [
  { id: 'rules', label: 'Rule-based', era: '1950s–1980s', how: 'Experts write patterns and grammars by hand.', pro: 'Transparent, no training data needed, precise on narrow domains.', con: 'Brittle; every exception needs a new rule; does not scale.' },
  { id: 'stat', label: 'Statistical ML', era: '1990s–2010s', how: 'Count features (words, n-grams) in labelled data and fit a probabilistic or linear model.', pro: 'Learns from data, robust to noise, fast and cheap.', con: 'Needs feature engineering; bag-of-words ignores order and meaning.' },
  { id: 'neural', label: 'Neural / deep learning', era: '2013–present', how: 'Learn dense representations end-to-end with neural networks (RNNs, Transformers).', pro: 'Captures context and meaning; state of the art on most tasks.', con: 'Needs large data and compute; harder to interpret; can hallucinate.' },
] as const;

function ApproachesExperiment() {
  const [tab, setTab] = useState<(typeof APPROACHES)[number]['id']>('rules');
  const a = APPROACHES.find((x) => x.id === tab)!;
  const sample = 'I absolutely loved this phone, but the battery is not great.';
  const lex = lexiconSentiment(sample);
  return (
    <div className="flex flex-col gap-3">
      <Tabs value={tab} onChange={setTab} tabs={APPROACHES.map((x) => ({ id: x.id, label: x.label }))} />
      <Card title={`${a.label} · ${a.era}`}>
        <p className="text-sm">{a.how}</p>
        <div className="mt-3 grid gap-2 sm:grid-cols-2">
          <Callout kind="success" title="Strengths">{a.pro}</Callout>
          <Callout kind="warning" title="Weaknesses">{a.con}</Callout>
        </div>
      </Card>
      {tab === 'rules' && (
        <Card title="Live: a rule-based sentiment lexicon on a tricky sentence">
          <p className="mb-2 font-mono text-sm">{sample}</p>
          <div className="flex flex-wrap gap-1">
            {lex.contributions.map((c, i) => (
              <TokenChip key={i} tone={c.final > 0 ? 'emerald' : c.final < 0 ? 'coral' : 'neutral'} title={c.modifiers.join(', ')}>
                {c.token}
                {c.final !== 0 && <sub className="ml-0.5">{c.final.toFixed(1)}</sub>}
              </TokenChip>
            ))}
          </div>
          <p className="mt-2 text-sm text-muted">
            Overall: <strong>{lex.label}</strong> (compound {lex.compound.toFixed(3)}). The rules apply negation ("not great") and intensifiers ("absolutely"), but one overall label cannot express "positive about the phone, negative about the battery". Module 09 covers aspect-based sentiment.
          </p>
        </Card>
      )}
      {tab !== 'rules' && <Callout kind="info">Later modules let you train statistical models (Module 08) and inspect neural attention and Transformers (Modules 12–14) on the same kinds of examples.</Callout>}
    </div>
  );
}

export default function Fundamentals() {
  const amb = useMemo(() => ambiguityTrace(), []);
  const codeTrace = useMemo(() => levelsTrace('The children were reading books about Chennai and loved them.'), []);
  return (
    <ModulePage
      slug="fundamentals"
      watch={<ConceptTheater title="Why language is hard: ambiguity" subtitle="One sentence, several meanings" trace={amb} render={(s) => <AmbiguityView s={s.current} />} badge={<SourceLabel kind="curated" />} />}
      experiments={[
        { id: 'levels', title: 'Levels of analysis', description: 'Run one sentence through characters → words → morphology → syntax → semantics.', node: <LevelsExperiment /> },
        { id: 'approaches', title: 'Rules vs statistics vs neural', description: 'Compare the three eras of NLP.', node: <ApproachesExperiment /> },
      ]}
      code={
        <CodeStudio
          trace={codeTrace}
          render={(s) => <LevelView s={s.current} />}
          code={{
            pseudocode: `chars     ← graphemes(text)\ntokens    ← word_tokenize(text)\nmorph     ← [(lemma(w), stem(w)) for w in tokens]\nsyntax    ← pos_tag(tokens); chunks ← np_chunk(syntax)\nsemantics ← ner(text), sentiment(text)\npragmatics ← (needs context — not computed)`,
            python: `import nltk\nfrom nltk.stem import PorterStemmer, WordNetLemmatizer\n\ntext = "The children were reading books about Chennai and loved them."\ntokens = nltk.word_tokenize(text)\nstem = PorterStemmer().stem\nlemma = WordNetLemmatizer().lemmatize\nprint([(t, lemma(t.lower()), stem(t)) for t in tokens])\nprint(nltk.pos_tag(tokens))\nprint(nltk.ne_chunk(nltk.pos_tag(tokens)))`,
            dependencies: 'nltk (with punkt, wordnet, averaged_perceptron_tagger, maxent_ne_chunker data)',
          }}
        />
      }
      analyze={
        <div className="grid gap-4 lg:grid-cols-2">
          <Card title="Why the rule-based pipeline fails">
            <ul className="list-disc space-y-1.5 pl-5 text-sm text-muted">
              <li>The POS tagger uses suffix rules and a small lexicon: unknown words default to NOUN.</li>
              <li>NER only finds names that are in its gazetteers or match patterns (dates, money).</li>
              <li>The sentiment lexicon does not understand sarcasm ("Great, another delay").</li>
              <li>Ambiguity (see Watch) cannot be resolved without world knowledge.</li>
            </ul>
          </Card>
          <Card title="Try these sentences in the Levels experiment">
            <ul className="space-y-1.5 font-mono text-sm">
              <li>Time flies like an arrow; fruit flies like a banana.</li>
              <li>Great, another delay. Just what I needed.</li>
              <li>Priya met Arjun at Infosys on 12 March 2024.</li>
            </ul>
          </Card>
        </div>
      }
    />
  );
}
