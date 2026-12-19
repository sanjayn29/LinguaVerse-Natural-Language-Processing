import { useMemo, useState } from 'react';
import { ModulePage } from '../../components/common/ModulePage';
import { ConceptTheater } from '../../components/concept-theater/ConceptTheater';
import { CodeStudio } from '../../components/code-editor/CodeStudio';
import { Badge, Callout, Card, Select, Slider, SourceLabel, Stat, Tabs, TextArea, cx } from '../../components/common/ui';
import { TokenChip, Bar } from '../../components/common/viz';
import type { TraceStep } from '../../types/trace';
import {
  sentenceTokenize, wordTokenize, charTokenize, byteTokenize, buildVocabulary, encodeWithVocab, trainBPE, bpeEncode, trainWordPiece, wordPieceEncodeWord, trainUnigram, unigramSegment, sentencePieceNormalize, END_OF_WORD, type BPEState,
} from '../../engines/tokenization';
import { simpleTokenize } from '../../engines/preprocessing';
import { useDebounced } from '../shared';

const BPE_CORPUS = 'low low low low low lower lower newest newest newest newest newest newest widest widest widest';
const TRAIN_CORPUS = `Tokenization splits text into tokens. Tokenizers learn subword units from a training corpus. Unhappiness and happiness share the subword happi. Learning, learner and learned share the subword learn. Transformers use subword tokenization so rare words become sequences of known pieces. Preprocessing and processing share process. Retokenization tokenizes text again.`;

const TONES = ['violet', 'cyan', 'emerald', 'amber', 'coral'] as const;

function BPEView({ s }: { s: BPEState }) {
  return (
    <div className="grid gap-3 lg:grid-cols-[1fr_14rem]">
      <div className="flex flex-col gap-2">
        <div className="text-xs font-semibold text-muted">Corpus words (as current symbols) × frequency</div>
        {s.words.map((w, i) => (
          <div key={i} className="flex flex-wrap items-center gap-1">
            {w.symbols.map((sym, j) => {
              const isNew = s.chosen && sym === s.chosen[0] + s.chosen[1];
              return (
                <TokenChip key={j} tone={isNew ? 'violet' : sym === END_OF_WORD ? 'neutral' : 'cyan'} active={isNew}>
                  {sym}
                </TokenChip>
              );
            })}
            <span className="ml-1 font-mono text-xs text-muted">×{w.freq}</span>
          </div>
        ))}
      </div>
      <div className="flex flex-col gap-2">
        {s.pairCounts.length > 0 && (
          <div>
            <div className="mb-1 text-xs font-semibold text-muted">Top pair counts</div>
            {s.pairCounts.slice(0, 6).map((p, i) => (
              <div key={i} className={cx('flex justify-between rounded px-1.5 py-0.5 font-mono text-xs', i === 0 && 'bg-violet/15 text-fg')}>
                <span>
                  {p.pair[0]} + {p.pair[1]}
                </span>
                <span>{p.count}</span>
              </div>
            ))}
          </div>
        )}
        <div>
          <div className="mb-1 text-xs font-semibold text-muted">Merges so far ({s.merges.length})</div>
          <ol className="list-decimal pl-5 font-mono text-xs">
            {s.merges.map((m, i) => (
              <li key={i}>
                {m[0]} + {m[1]} → {m[0] + m[1]}
              </li>
            ))}
          </ol>
        </div>
        <Badge tone="cyan">Vocabulary size: {s.vocab.length}</Badge>
      </div>
    </div>
  );
}

type Method = 'whitespace' | 'word' | 'char' | 'byte' | 'sentence' | 'bpe' | 'wordpiece' | 'unigram';

function TokenizerPlayground() {
  const [text, setText] = useState("Tokenizers don't see words — they see pieces: unhappiness, re-tokenization, naïve café 🙂.");
  const [method, setMethod] = useState<Method>('bpe');
  const [merges, setMerges] = useState(60);
  const deb = useDebounced(text);
  const bpe = useMemo(() => trainBPE(TRAIN_CORPUS, merges), [merges]);
  const wp = useMemo(() => new Set(trainWordPiece(TRAIN_CORPUS, merges).vocab), [merges]);
  const uni = useMemo(() => trainUnigram(TRAIN_CORPUS), []);
  const tokens = useMemo(() => {
    switch (method) {
      case 'whitespace': return deb.split(/\s+/).filter(Boolean);
      case 'word': return wordTokenize(deb);
      case 'char': return charTokenize(deb);
      case 'byte': return byteTokenize(deb).map((b) => '0x' + b.toString(16).padStart(2, '0'));
      case 'sentence': return sentenceTokenize(deb);
      case 'bpe': return bpeEncode(deb.toLowerCase(), bpe.merges);
      case 'wordpiece': return simpleTokenize(deb.toLowerCase()).flatMap((w) => wordPieceEncodeWord(w, wp));
      case 'unigram': return simpleTokenize(deb.toLowerCase()).flatMap((w) => unigramSegment(w, uni).pieces.map((p, j) => (j === 0 ? '▁' + p : p)));
    }
  }, [deb, method, bpe, wp, uni]);
  const vocab = useMemo(() => buildVocabulary(tokens), [tokens]);
  const ids = encodeWithVocab(tokens, vocab);
  const unk = tokens.filter((t) => t === '[UNK]').length;
  const chars = [...deb].length;
  return (
    <div className="flex flex-col gap-3">
      <TextArea value={text} onChange={setText} rows={2} label="Text to tokenize" maxLength={2000} />
      <div className="grid gap-3 md:grid-cols-[1fr_16rem]">
        <Tabs<Method>
          size="sm"
          value={method}
          onChange={setMethod}
          tabs={[
            { id: 'whitespace', label: 'Whitespace' },
            { id: 'word', label: 'Word (rules)' },
            { id: 'sentence', label: 'Sentence' },
            { id: 'char', label: 'Character' },
            { id: 'byte', label: 'Byte (UTF-8)' },
            { id: 'bpe', label: 'BPE' },
            { id: 'wordpiece', label: 'WordPiece' },
            { id: 'unigram', label: 'Unigram' },
          ]}
        />
        {(method === 'bpe' || method === 'wordpiece') && <Slider label="Merges learned" value={merges} min={0} max={200} step={5} onChange={setMerges} />}
      </div>
      {(method === 'bpe' || method === 'wordpiece' || method === 'unigram') && (
        <Callout kind="info">
          This subword tokenizer was trained live on a {TRAIN_CORPUS.split(' ').length}-word corpus (shown under Code &amp; Math). Real tokenizers train on billions of words, so their pieces differ. {method === 'wordpiece' && '"##" marks a piece that continues a word.'}
          {method === 'unigram' && ' "▁" marks the start of a word (SentencePiece convention). Probabilities come from one counting pass; real Unigram LM training prunes with EM.'}
          {method === 'bpe' && ` "${END_OF_WORD}" marks the end of a word.`}
        </Callout>
      )}
      <div className="flex flex-wrap gap-1.5 rounded-xl border border-line bg-card2/40 p-3">
        {tokens.map((t, i) => (
          <TokenChip key={i} tone={t === '[UNK]' ? 'coral' : TONES[i % TONES.length]} title={`id ${ids[i]}`}>
            {t}
          </TokenChip>
        ))}
      </div>
      <div className="grid grid-cols-2 gap-2 md:grid-cols-4">
        <Stat label="Tokens" value={tokens.length} />
        <Stat label="Unique tokens" value={vocab.idToToken.length - 5} tone="cyan" sub="+5 special tokens" />
        <Stat label="Characters per token" value={tokens.length ? (chars / tokens.length).toFixed(2) : '—'} tone="emerald" />
        <Stat label="Unknown tokens" value={unk} tone={unk ? 'coral' : 'emerald'} />
      </div>
      <Card title="Token → ID mapping" subtitle="IDs 0–4 are reserved special tokens; the rest are ordered by frequency">
        <div className="flex flex-wrap gap-1 font-mono text-xs">
          {vocab.idToToken.slice(0, 60).map((t, i) => (
            <span key={i} className={cx('rounded border border-line px-1.5 py-0.5', i < 5 ? 'text-amber' : 'text-muted')}>
              {i}:{t}
            </span>
          ))}
        </div>
        <p className="mt-2 font-mono text-xs text-muted">encoded = [{ids.slice(0, 40).join(', ')}{ids.length > 40 ? ', …' : ''}]</p>
      </Card>
    </div>
  );
}

function BPETrainer() {
  const [corpus, setCorpus] = useState(BPE_CORPUS);
  const [n, setN] = useState(10);
  const deb = useDebounced(corpus);
  const { trace } = useMemo(() => trainBPE(deb, n), [deb, n]);
  const [i, setI] = useState(0);
  const step = trace[Math.min(i, trace.length - 1)];
  return (
    <div className="flex flex-col gap-3">
      <div className="grid gap-3 md:grid-cols-[1fr_14rem]">
        <TextArea value={corpus} onChange={setCorpus} rows={2} label="Training corpus" maxLength={3000} />
        <Slider label="Number of merges" value={n} min={1} max={40} onChange={setN} />
      </div>
      <Slider label={`Training step: ${step?.title ?? ''}`} value={Math.min(i, trace.length - 1)} min={0} max={trace.length - 1} onChange={setI} />
      {step && (
        <>
          <p className="text-sm text-muted">{step.explanation}</p>
          <BPEView s={step.current} />
        </>
      )}
    </div>
  );
}

function CompareSubwords() {
  const [word, setWord] = useState('retokenization');
  const bpe = useMemo(() => trainBPE(TRAIN_CORPUS, 80), []);
  const wp = useMemo(() => new Set(trainWordPiece(TRAIN_CORPUS, 80).vocab), []);
  const uni = useMemo(() => trainUnigram(TRAIN_CORPUS), []);
  const w = word.toLowerCase().replace(/[^\p{L}\p{N}]/gu, '');
  const rows = [
    { name: 'BPE (80 merges)', pieces: bpeEncode(w, bpe.merges), how: 'Apply the learned merges in order.' },
    { name: 'WordPiece (80 merges)', pieces: wordPieceEncodeWord(w, wp), how: 'Greedy longest match from the left against the vocabulary.' },
    { name: 'Unigram (Viterbi)', pieces: unigramSegment(w, uni).pieces, how: `Most probable segmentation (log p = ${unigramSegment(w, uni).logProb.toFixed(2)}).` },
    { name: 'Character', pieces: charTokenize(w), how: 'Never unknown, but sequences become long.' },
  ];
  return (
    <div className="flex flex-col gap-3">
      <Select<string>
        label="Word"
        value={word}
        onChange={setWord}
        options={['retokenization', 'unhappiness', 'learners', 'transformers', 'preprocessing', 'antidisestablishment'].map((v) => ({ value: v, label: v }))}
      />
      {rows.map((r) => (
        <div key={r.name} className="rounded-xl border border-line bg-card2/50 p-3">
          <div className="mb-1 flex items-center justify-between text-sm">
            <span className="font-semibold">{r.name}</span>
            <Badge tone="cyan">{r.pieces.length} pieces</Badge>
          </div>
          <div className="flex flex-wrap gap-1">
            {r.pieces.map((p, i) => (
              <TokenChip key={i} tone={p === '[UNK]' ? 'coral' : TONES[i % TONES.length]}>
                {p}
              </TokenChip>
            ))}
          </div>
          <p className="mt-1 text-xs text-muted">{r.how}</p>
        </div>
      ))}
      <p className="text-xs text-muted">SentencePiece view of a sentence: <span className="font-mono">{sentencePieceNormalize('Tokenizers see pieces')}</span></p>
    </div>
  );
}

function VocabTradeoff() {
  const steps = [0, 10, 25, 50, 100, 150, 200];
  const sample = 'Transformers learn subword tokenization so unhappiness and retokenization become known pieces.';
  const data = steps.map((m) => {
    const { merges, vocab } = trainBPE(TRAIN_CORPUS, m);
    return { m, vocab: vocab.length, tokens: bpeEncode(sample.toLowerCase(), merges).length };
  });
  const maxT = Math.max(...data.map((d) => d.tokens));
  const maxV = Math.max(...data.map((d) => d.vocab));
  return (
    <Card title="Vocabulary size vs sequence length (BPE)" subtitle={`Each row retrains BPE on the training corpus and encodes: "${sample}"`}>
      <SourceLabel kind="computed" />
      <div className="mt-3 grid gap-2">
        {data.map((d) => (
          <div key={d.m} className="grid grid-cols-[6rem_1fr_1fr] items-center gap-3 text-xs">
            <span className="font-mono">{d.m} merges</span>
            <Bar value={d.vocab} max={maxV} tone="cyan" right={`vocab ${d.vocab}`} />
            <Bar value={d.tokens} max={maxT} tone="amber" right={`${d.tokens} tokens`} />
          </div>
        ))}
      </div>
      <p className="mt-3 text-sm text-muted">More merges mean a larger vocabulary and shorter sequences. Shorter sequences make attention cheaper (cost grows with n²), but a larger vocabulary means a bigger embedding table and rarer tokens with fewer training examples. The curve flattens once every corpus word has become a single symbol.</p>
    </Card>
  );
}

export default function Tokenization() {
  const theater = useMemo(() => trainBPE(BPE_CORPUS, 6).trace, []);
  const render = (s: TraceStep<BPEState>) => <BPEView s={s.current} />;
  return (
    <ModulePage
      slug="tokenization"
      watch={<ConceptTheater title="Byte Pair Encoding, merge by merge" subtitle={`Corpus: "${BPE_CORPUS}"`} trace={theater} render={render} badge={<SourceLabel kind="computed" />} />}
      experiments={[
        { id: 'playground', title: 'Tokenizer playground', description: 'Eight tokenizers on your own text, with IDs and statistics.', node: <TokenizerPlayground /> },
        { id: 'bpe-trainer', title: 'Train your own BPE', description: 'Edit the corpus and step through training.', node: <BPETrainer /> },
        { id: 'compare', title: 'BPE vs WordPiece vs Unigram', description: 'Segment the same word three ways.', node: <CompareSubwords /> },
      ]}
      code={
        <CodeStudio
          trace={theater}
          render={render}
          code={{
            pseudocode: `words ← count(corpus.split())\nsplit each word into chars + "</w>"\nvocab ← all characters\nrepeat num_merges times:\n    pairs ← count adjacent symbol pairs (weighted by word freq)\n    (a, b) ← argmax(pairs)   # ties: alphabetical\n    if no pairs: stop\n    replace "a b" with "ab" in every word\n    merges.append((a, b)); vocab.add(ab)\nreturn merges, vocab`,
            python: `from collections import Counter\n\ndef train_bpe(corpus: str, num_merges: int):\n    words = Counter(corpus.split())\n    splits = {w: list(w) + ["</w>"] for w in words}\n    merges = []\n    for _ in range(num_merges):\n        pairs = Counter()\n        for w, f in words.items():\n            s = splits[w]\n            for a, b in zip(s, s[1:]):\n                pairs[(a, b)] += f\n        if not pairs:\n            break\n        (a, b), _ = min(pairs.items(), key=lambda kv: (-kv[1], kv[0]))\n        for w in words:\n            s, out, i = splits[w], [], 0\n            while i < len(s):\n                if i < len(s) - 1 and s[i] == a and s[i + 1] == b:\n                    out.append(a + b); i += 2\n                else:\n                    out.append(s[i]); i += 1\n            splits[w] = out\n        merges.append((a, b))\n    return merges\n\nprint(train_bpe("${BPE_CORPUS}", 6))`,
            formulas: [
              { label: 'BPE merge choice', tex: '(a,b)^* = \\arg\\max_{(a,b)} \\sum_{w} f(w)\\,\\#_{(a,b)}(w)' },
              { label: 'WordPiece merge score', tex: '\\text{score}(a,b) = \\frac{\\text{count}(ab)}{\\text{count}(a)\\,\\text{count}(b)}' },
              { label: 'Unigram segmentation', tex: 'x^* = \\arg\\max_{x \\in S(w)} \\sum_i \\log p(x_i)' },
            ],
          }}
        />
      }
      analyze={<VocabTradeoff />}
    />
  );
}
