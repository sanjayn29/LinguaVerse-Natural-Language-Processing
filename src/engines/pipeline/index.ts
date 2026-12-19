import { basicTokens, lemmatize, porterStem, removeHtml, removePunctuation, removeUrls, normalizeWhitespace, STOP_WORDS, simpleTokenize } from '../preprocessing';
import { CountVectorizer, TfidfVectorizer } from '../vectorization';
import { lexiconSentiment } from '../linguistics/sentiment';
import { ruleBasedNER } from '../linguistics/ner';
import { trainAndEvaluate, predict, type TrainedPipeline } from '../classification';
import { CLASSIFICATION_DATASETS, LM_CORPUS } from '../../datasets';
import { buildRetriever, search } from '../retrieval';
import { trainWord2Vec, DEFAULT_W2V, type W2VModel } from '../embeddings';
import { sentenceTokenize } from '../tokenization';

export type DataKind = 'text' | 'texts' | 'tokens' | 'tokenLists' | 'matrix' | 'vectors' | 'label' | 'entities' | 'ranking';

export interface PipelineValue {
  kind: DataKind;
  value: unknown;
  meta?: Record<string, unknown>;
}

export type NodeType =
  | 'textInput' | 'documentUpload' | 'lowercase' | 'clean' | 'tokenize' | 'stopwords' | 'stem' | 'lemmatize'
  | 'bow' | 'tfidf' | 'embeddings' | 'classify' | 'sentiment' | 'ner' | 'similarity' | 'output';

export interface NodeSpec {
  type: NodeType;
  label: string;
  category: 'Input' | 'Preprocess' | 'Represent' | 'Model' | 'Output';
  accepts: DataKind[]; // empty = source node
  produces: DataKind[]; // possible output kinds
  description: string;
  defaultConfig?: Record<string, unknown>;
}

export const NODE_SPECS: Record<NodeType, NodeSpec> = {
  textInput: { type: 'textInput', label: 'Text Input', category: 'Input', accepts: [], produces: ['text'], description: 'A piece of text typed by you.', defaultConfig: { text: 'The students are studying Natural Language Processing at Anna University in Chennai!' } },
  documentUpload: { type: 'documentUpload', label: 'Document Upload', category: 'Input', accepts: [], produces: ['texts'], description: 'A TXT/MD/CSV file split into paragraphs (or lines).', defaultConfig: { text: '', fileName: '' } },
  lowercase: { type: 'lowercase', label: 'Lowercase', category: 'Preprocess', accepts: ['text', 'texts'], produces: ['text', 'texts'], description: 'Case-folds text.' },
  clean: { type: 'clean', label: 'Text Cleaning', category: 'Preprocess', accepts: ['text', 'texts'], produces: ['text', 'texts'], description: 'Removes HTML, URLs and punctuation; normalizes whitespace.' },
  tokenize: { type: 'tokenize', label: 'Tokenization', category: 'Preprocess', accepts: ['text', 'texts'], produces: ['tokens', 'tokenLists'], description: 'Splits text into word tokens.' },
  stopwords: { type: 'stopwords', label: 'Stop Word Removal', category: 'Preprocess', accepts: ['tokens', 'tokenLists'], produces: ['tokens', 'tokenLists'], description: 'Drops frequent function words.' },
  stem: { type: 'stem', label: 'Stemming', category: 'Preprocess', accepts: ['tokens', 'tokenLists'], produces: ['tokens', 'tokenLists'], description: 'Porter stemmer.' },
  lemmatize: { type: 'lemmatize', label: 'Lemmatization', category: 'Preprocess', accepts: ['tokens', 'tokenLists'], produces: ['tokens', 'tokenLists'], description: 'Dictionary lemmatizer.' },
  bow: { type: 'bow', label: 'Bag of Words', category: 'Represent', accepts: ['text', 'texts', 'tokens', 'tokenLists'], produces: ['matrix'], description: 'Document-term count matrix.' },
  tfidf: { type: 'tfidf', label: 'TF-IDF', category: 'Represent', accepts: ['text', 'texts', 'tokens', 'tokenLists'], produces: ['matrix'], description: 'TF-IDF weighted matrix (smooth idf, l2).' },
  embeddings: { type: 'embeddings', label: 'Embeddings', category: 'Represent', accepts: ['text', 'texts', 'tokens', 'tokenLists'], produces: ['vectors'], description: 'Average of Word2Vec vectors (16-d, trained in-browser on the built-in corpus).' },
  classify: { type: 'classify', label: 'Classification', category: 'Model', accepts: ['text', 'texts', 'tokens', 'tokenLists'], produces: ['label'], description: 'Naive Bayes trained on a built-in dataset.', defaultConfig: { dataset: 'spam' } },
  sentiment: { type: 'sentiment', label: 'Sentiment Analysis', category: 'Model', accepts: ['text', 'texts', 'tokens', 'tokenLists'], produces: ['label'], description: 'Lexicon-based sentiment.' },
  ner: { type: 'ner', label: 'Entity Recognition', category: 'Model', accepts: ['text', 'texts'], produces: ['entities'], description: 'Rule-based NER.' },
  similarity: { type: 'similarity', label: 'Similarity Search', category: 'Model', accepts: ['texts', 'text'], produces: ['ranking'], description: 'BM25 search over incoming documents (sentences if a single text).', defaultConfig: { query: 'language processing' } },
  output: { type: 'output', label: 'Output', category: 'Output', accepts: ['text', 'texts', 'tokens', 'tokenLists', 'matrix', 'vectors', 'label', 'entities', 'ranking'], produces: [], description: 'Displays the incoming data.' },
};

export interface PNode {
  id: string;
  type: NodeType;
  config?: Record<string, unknown>;
}
export interface PEdge {
  id?: string;
  source: string;
  target: string;
}

export function canConnect(sourceType: NodeType, targetType: NodeType): { ok: boolean; reason?: string } {
  const s = NODE_SPECS[sourceType];
  const t = NODE_SPECS[targetType];
  if (s.produces.length === 0) return { ok: false, reason: `${s.label} has no output.` };
  if (t.accepts.length === 0) return { ok: false, reason: `${t.label} is a source node and takes no input.` };
  const common = s.produces.filter((k) => t.accepts.includes(k));
  return common.length ? { ok: true } : { ok: false, reason: `${t.label} accepts ${t.accepts.join('/')} but ${s.label} produces ${s.produces.join('/')}.` };
}

/** Kahn's algorithm. Returns the order or the ids involved in a cycle. */
export function topologicalSort(nodes: PNode[], edges: PEdge[]): { order: string[]; cycle: string[] | null } {
  const indeg = new Map(nodes.map((n) => [n.id, 0]));
  const adj = new Map(nodes.map((n) => [n.id, [] as string[]]));
  for (const e of edges) {
    if (!indeg.has(e.source) || !indeg.has(e.target)) continue;
    adj.get(e.source)!.push(e.target);
    indeg.set(e.target, indeg.get(e.target)! + 1);
  }
  const queue = nodes.filter((n) => indeg.get(n.id) === 0).map((n) => n.id);
  const order: string[] = [];
  while (queue.length) {
    const id = queue.shift()!;
    order.push(id);
    for (const nx of adj.get(id)!) {
      indeg.set(nx, indeg.get(nx)! - 1);
      if (indeg.get(nx) === 0) queue.push(nx);
    }
  }
  if (order.length < nodes.length) return { order, cycle: nodes.filter((n) => !order.includes(n.id)).map((n) => n.id) };
  return { order, cycle: null };
}

export function wouldCreateCycle(nodes: PNode[], edges: PEdge[], edge: PEdge): boolean {
  return topologicalSort(nodes, [...edges, edge]).cycle !== null;
}

let w2vCache: W2VModel | null = null;
const classifierCache = new Map<string, TrainedPipeline>();

function getW2V(): W2VModel {
  if (!w2vCache) w2vCache = trainWord2Vec(LM_CORPUS, { ...DEFAULT_W2V, epochs: 40 });
  return w2vCache;
}

function getClassifier(id: string): TrainedPipeline {
  if (!classifierCache.has(id)) {
    const ds = CLASSIFICATION_DATASETS.find((d) => d.id === id) ?? CLASSIFICATION_DATASETS[0];
    classifierCache.set(id, trainAndEvaluate(ds.texts, ds.labels, { model: 'naive-bayes', features: 'bow', testRatio: 0.2, seed: 1, removeStopWords: true, ngramMax: 1, hyper: { alpha: 1 } }));
  }
  return classifierCache.get(id)!;
}

const asTexts = (v: PipelineValue): string[] => {
  switch (v.kind) {
    case 'text': return [v.value as string];
    case 'texts': return v.value as string[];
    case 'tokens': return [(v.value as string[]).join(' ')];
    case 'tokenLists': return (v.value as string[][]).map((t) => t.join(' '));
    default: throw new Error(`Cannot convert ${v.kind} to text`);
  }
};
const isMulti = (v: PipelineValue) => v.kind === 'texts' || v.kind === 'tokenLists';

function mapText(v: PipelineValue, f: (s: string) => string): PipelineValue {
  return v.kind === 'text' ? { kind: 'text', value: f(v.value as string) } : { kind: 'texts', value: (v.value as string[]).map(f) };
}
function mapTokens(v: PipelineValue, f: (t: string[]) => string[]): PipelineValue {
  return v.kind === 'tokens' ? { kind: 'tokens', value: f(v.value as string[]) } : { kind: 'tokenLists', value: (v.value as string[][]).map(f) };
}

export function runNode(node: PNode, input: PipelineValue | null): PipelineValue {
  const spec = NODE_SPECS[node.type];
  const cfg = { ...spec.defaultConfig, ...node.config };
  if (spec.accepts.length && !input) throw new Error(`${spec.label} has no input connected.`);
  if (input && spec.accepts.length && !spec.accepts.includes(input.kind)) throw new Error(`${spec.label} cannot accept ${input.kind}.`);
  switch (node.type) {
    case 'textInput': {
      const text = String(cfg.text ?? '');
      if (!text.trim()) throw new Error('Text Input is empty.');
      return { kind: 'text', value: text };
    }
    case 'documentUpload': {
      const text = String(cfg.text ?? '');
      if (!text.trim()) throw new Error('No document uploaded yet.');
      const paras = text.split(/\n\s*\n/).map((p) => p.trim()).filter(Boolean);
      const parts = paras.length > 1 ? paras : text.split(/\n/).map((p) => p.trim()).filter(Boolean);
      return { kind: 'texts', value: parts.slice(0, 500), meta: { fileName: cfg.fileName } };
    }
    case 'lowercase': return mapText(input!, (s) => s.toLocaleLowerCase());
    case 'clean': return mapText(input!, (s) => normalizeWhitespace(removePunctuation(removeUrls(removeHtml(s)))));
    case 'tokenize': return isMulti(input!) ? { kind: 'tokenLists', value: asTexts(input!).map(simpleTokenize) } : { kind: 'tokens', value: simpleTokenize(asTexts(input!)[0]) };
    case 'stopwords': return mapTokens(input!, (t) => t.filter((w) => !STOP_WORDS.has(w.toLowerCase())));
    case 'stem': return mapTokens(input!, (t) => t.map((w) => porterStem(w)));
    case 'lemmatize': return mapTokens(input!, (t) => t.map((w) => lemmatize(w).lemma));
    case 'bow':
    case 'tfidf': {
      const docs = asTexts(input!);
      const v = node.type === 'bow' ? new CountVectorizer().fit(docs) : new TfidfVectorizer().fit(docs);
      return { kind: 'matrix', value: v.transform(docs), meta: { vocabulary: v.vocabulary } };
    }
    case 'embeddings': {
      const m = getW2V();
      const vecs = asTexts(input!).map((d) => {
        const toks = basicTokens(d).filter((w) => m.index.has(w));
        if (!toks.length) return new Array(m.options.dim).fill(0);
        return m.W[0].map((_, j) => toks.reduce((s, w) => s + m.W[m.index.get(w)!][j], 0) / toks.length);
      });
      return { kind: 'vectors', value: vecs, meta: { dim: m.options.dim, source: 'Word2Vec (in-browser, built-in corpus)', coverage: 'words outside the 100-word corpus vocabulary are ignored' } };
    }
    case 'classify': {
      const p = getClassifier(String(cfg.dataset));
      const preds = asTexts(input!).map((t) => predict(p, t).label);
      return { kind: 'label', value: preds, meta: { model: 'Multinomial Naive Bayes', dataset: String(cfg.dataset), heldOutAccuracy: p.report.accuracy } };
    }
    case 'sentiment': {
      const r = asTexts(input!).map((t) => lexiconSentiment(t));
      return { kind: 'label', value: r.map((x) => x.label), meta: { compound: r.map((x) => +x.compound.toFixed(3)), method: 'lexicon' } };
    }
    case 'ner': return { kind: 'entities', value: asTexts(input!).map((t) => ruleBasedNER(t)) };
    case 'similarity': {
      let docs = asTexts(input!);
      if (docs.length === 1) docs = sentenceTokenize(docs[0]);
      const r = buildRetriever(docs.map((_, i) => `d${i + 1}`), docs);
      const q = String(cfg.query ?? '');
      if (!q.trim()) throw new Error('Similarity Search needs a query.');
      return { kind: 'ranking', value: search(r, q, 'bm25', 5).map((h) => ({ doc: docs[h.index], score: +h.score.toFixed(4) })), meta: { query: q, method: 'BM25' } };
    }
    case 'output': return input!;
  }
}

export interface RunResult {
  order: string[];
  results: Record<string, { value?: PipelineValue; error?: string; input?: PipelineValue | null }>;
  cycle: string[] | null;
}

/** Executes nodes in dependency order. Each node uses the value of its (first) incoming edge. Errors propagate downstream as "upstream failed". */
export function runPipeline(nodes: PNode[], edges: PEdge[]): RunResult {
  const { order, cycle } = topologicalSort(nodes, edges);
  const results: RunResult['results'] = {};
  if (cycle) {
    for (const id of cycle) results[id] = { error: 'Part of a cycle — pipelines must be acyclic.' };
    return { order, results, cycle };
  }
  const byId = new Map(nodes.map((n) => [n.id, n]));
  for (const id of order) {
    const node = byId.get(id)!;
    const incoming = edges.filter((e) => e.target === id);
    if (incoming.length > 1) {
      results[id] = { error: 'Only one incoming connection is supported per node.' };
      continue;
    }
    const src = incoming[0]?.source;
    if (src && !results[src]?.value) {
      results[id] = { error: 'Upstream node failed or produced no output.' };
      continue;
    }
    const input = src ? results[src].value! : null;
    try {
      results[id] = { value: runNode(node, input), input };
    } catch (e) {
      results[id] = { error: (e as Error).message, input };
    }
  }
  return { order, results, cycle: null };
}
