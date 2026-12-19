import { makeTracer, type Trace } from '../../types/trace';
import { argmax, cosine, dot, logSumExp, softmax } from '../../utils/math';
import { createRng, shuffle } from '../../utils/random';
import { CountVectorizer, TfidfVectorizer } from '../vectorization';
import { classificationReport, confusionMatrix, type ClassificationReport, type ConfusionMatrix } from '../evaluation';

export type ModelType = 'naive-bayes' | 'logistic-regression' | 'svm' | 'knn' | 'decision-tree';
export type FeatureType = 'bow' | 'binary' | 'tfidf';

export const MODEL_INFO: Record<ModelType, { name: string; short: string; description: string }> = {
  'naive-bayes': { name: 'Multinomial Naive Bayes', short: 'NB', description: 'Generative model. Assumes words are conditionally independent given the class; uses Laplace (add-α) smoothing and log probabilities.' },
  'logistic-regression': { name: 'Logistic (Softmax) Regression', short: 'LR', description: 'Discriminative linear model trained by full-batch gradient descent on cross-entropy loss with L2 regularization.' },
  svm: { name: 'Linear SVM (one-vs-rest)', short: 'SVM', description: 'Maximizes the margin with hinge loss, trained by the Pegasos sub-gradient algorithm.' },
  knn: { name: 'K-Nearest Neighbours', short: 'KNN', description: 'Lazy learner. Predicts the majority label of the k most cosine-similar training documents.' },
  'decision-tree': { name: 'Decision Tree (Gini)', short: 'DT', description: 'Greedy binary splits on "term present?" features that minimize Gini impurity.' },
};

export interface Classifier {
  type: ModelType;
  labels: string[];
  fit(X: number[][], y: number[]): void;
  predictScores(x: number[]): number[]; // one score per label (higher = more likely)
}

/* ---------------------------- Naive Bayes ---------------------------- */

export class MultinomialNB implements Classifier {
  type: ModelType = 'naive-bayes';
  logPrior: number[] = [];
  logLikelihood: number[][] = [];
  featureCounts: number[][] = [];
  classCounts: number[] = [];
  totals: number[] = [];
  constructor(public labels: string[], public alpha = 1) {
    if (!(alpha > 0)) throw new Error('alpha must be > 0');
  }
  fit(X: number[][], y: number[]) {
    const C = this.labels.length;
    const V = X[0]?.length ?? 0;
    this.classCounts = new Array(C).fill(0);
    this.featureCounts = Array.from({ length: C }, () => new Array(V).fill(0));
    X.forEach((x, i) => {
      this.classCounts[y[i]]++;
      for (let j = 0; j < V; j++) this.featureCounts[y[i]][j] += x[j];
    });
    this.logPrior = this.classCounts.map((c) => Math.log(c / X.length));
    this.totals = this.featureCounts.map((row) => row.reduce((a, b) => a + b, 0));
    this.logLikelihood = this.featureCounts.map((row, c) => row.map((cnt) => Math.log((cnt + this.alpha) / (this.totals[c] + this.alpha * V))));
  }
  predictScores(x: number[]): number[] {
    return this.labels.map((_, c) => this.logPrior[c] + x.reduce((s, v, j) => s + (v ? v * this.logLikelihood[c][j] : 0), 0));
  }
}

/* ------------------------ Logistic regression ------------------------ */

export class SoftmaxRegression implements Classifier {
  type: ModelType = 'logistic-regression';
  W: number[][] = [];
  b: number[] = [];
  lossHistory: number[] = [];
  constructor(public labels: string[], public lr = 0.5, public epochs = 200, public l2 = 1e-3) {}
  fit(X: number[][], y: number[]) {
    const C = this.labels.length;
    const V = X[0]?.length ?? 0;
    const n = X.length;
    this.W = Array.from({ length: C }, () => new Array(V).fill(0));
    this.b = new Array(C).fill(0);
    this.lossHistory = [];
    for (let e = 0; e < this.epochs; e++) {
      const gW = Array.from({ length: C }, () => new Array(V).fill(0));
      const gb = new Array(C).fill(0);
      let loss = 0;
      for (let i = 0; i < n; i++) {
        const z = this.W.map((w, c) => dot(w, X[i]) + this.b[c]);
        const p = softmax(z);
        loss -= Math.log(Math.max(p[y[i]], 1e-12));
        for (let c = 0; c < C; c++) {
          const err = p[c] - (c === y[i] ? 1 : 0);
          gb[c] += err;
          if (err !== 0) for (let j = 0; j < V; j++) if (X[i][j]) gW[c][j] += err * X[i][j];
        }
      }
      for (let c = 0; c < C; c++) {
        this.b[c] -= (this.lr * gb[c]) / n;
        for (let j = 0; j < V; j++) this.W[c][j] -= this.lr * (gW[c][j] / n + this.l2 * this.W[c][j]);
      }
      this.lossHistory.push(loss / n);
    }
  }
  predictScores(x: number[]): number[] {
    return softmax(this.W.map((w, c) => dot(w, x) + this.b[c]));
  }
}

/* ----------------------------- Linear SVM ---------------------------- */

export class LinearSVM implements Classifier {
  type: ModelType = 'svm';
  W: number[][] = [];
  b: number[] = [];
  constructor(public labels: string[], public lambda = 0.01, public epochs = 30, public seed = 1) {}
  fit(X: number[][], y: number[]) {
    const V = X[0]?.length ?? 0;
    const rng = createRng(this.seed);
    this.W = [];
    this.b = [];
    for (let c = 0; c < this.labels.length; c++) {
      const w = new Array(V).fill(0);
      let b = 0;
      let t = 0;
      for (let e = 0; e < this.epochs; e++) {
        for (const i of shuffle(X.map((_, k) => k), rng)) {
          t++;
          const eta = 1 / (this.lambda * t);
          const yi = y[i] === c ? 1 : -1;
          const margin = yi * (dot(w, X[i]) + b);
          for (let j = 0; j < V; j++) w[j] *= 1 - eta * this.lambda;
          if (margin < 1) {
            for (let j = 0; j < V; j++) if (X[i][j]) w[j] += eta * yi * X[i][j];
            b += eta * yi * 0.1;
          }
        }
      }
      this.W.push(w);
      this.b.push(b);
    }
  }
  predictScores(x: number[]): number[] {
    return this.W.map((w, c) => dot(w, x) + this.b[c]);
  }
}

/* -------------------------------- KNN -------------------------------- */

export class KNN implements Classifier {
  type: ModelType = 'knn';
  X: number[][] = [];
  y: number[] = [];
  constructor(public labels: string[], public k = 3) {}
  fit(X: number[][], y: number[]) {
    this.X = X;
    this.y = y;
  }
  neighbours(x: number[]) {
    return this.X.map((xi, i) => ({ i, sim: cosine(x, xi), label: this.y[i] }))
      .sort((a, b) => b.sim - a.sim || a.i - b.i)
      .slice(0, Math.max(1, Math.min(this.k, this.X.length)));
  }
  predictScores(x: number[]): number[] {
    const votes = new Array(this.labels.length).fill(0);
    const nb = this.neighbours(x);
    // tiny similarity-weighted tie-breaker so ties are resolved by closeness, not label order
    for (const n of nb) votes[n.label] += 1 + n.sim * 1e-6;
    return votes.map((v) => v / nb.length);
  }
}

/* --------------------------- Decision tree --------------------------- */

interface TreeNode {
  feature?: number;
  left?: TreeNode; // feature absent
  right?: TreeNode; // feature present
  counts: number[];
}

function gini(counts: number[]): number {
  const n = counts.reduce((a, b) => a + b, 0);
  return n === 0 ? 0 : 1 - counts.reduce((s, c) => s + (c / n) ** 2, 0);
}

export class DecisionTree implements Classifier {
  type: ModelType = 'decision-tree';
  root: TreeNode = { counts: [] };
  constructor(public labels: string[], public maxDepth = 6, public minSamples = 2) {}
  fit(X: number[][], y: number[]) {
    this.root = this.build(X.map((_, i) => i), X, y, 0);
  }
  private build(idx: number[], X: number[][], y: number[], depth: number): TreeNode {
    const counts = new Array(this.labels.length).fill(0);
    idx.forEach((i) => counts[y[i]]++);
    const node: TreeNode = { counts };
    if (depth >= this.maxDepth || idx.length < this.minSamples || gini(counts) === 0) return node;
    const V = X[0]?.length ?? 0;
    let best = { f: -1, score: gini(counts) - 1e-9 };
    for (let f = 0; f < V; f++) {
      const l = new Array(this.labels.length).fill(0);
      const r = new Array(this.labels.length).fill(0);
      for (const i of idx) (X[i][f] > 0 ? r : l)[y[i]]++;
      const nl = l.reduce((a, b) => a + b, 0);
      const nr = r.reduce((a, b) => a + b, 0);
      if (nl === 0 || nr === 0) continue;
      const score = (nl * gini(l) + nr * gini(r)) / idx.length;
      if (score < best.score) best = { f, score };
    }
    if (best.f < 0) return node;
    node.feature = best.f;
    node.left = this.build(idx.filter((i) => !(X[i][best.f] > 0)), X, y, depth + 1);
    node.right = this.build(idx.filter((i) => X[i][best.f] > 0), X, y, depth + 1);
    return node;
  }
  predictScores(x: number[]): number[] {
    let n = this.root;
    while (n.feature !== undefined && n.left && n.right) n = x[n.feature] > 0 ? n.right : n.left;
    const s = n.counts.reduce((a, b) => a + b, 0);
    return n.counts.map((c) => (s ? c / s : 0));
  }
  depth(n: TreeNode = this.root): number {
    return n.left && n.right ? 1 + Math.max(this.depth(n.left), this.depth(n.right)) : 0;
  }
}

/* ----------------------------- Pipeline ------------------------------ */

export interface SplitResult {
  trainIdx: number[];
  testIdx: number[];
}

/** Stratified, seeded train/test split: each label contributes ≈ testRatio of its samples to the test set (at least one stays in training). */
export function stratifiedSplit(labels: string[], testRatio: number, seed: number): SplitResult {
  if (!(testRatio > 0 && testRatio < 1)) throw new Error('Test ratio must be between 0 and 1');
  const rng = createRng(seed);
  const by = new Map<string, number[]>();
  labels.forEach((l, i) => by.set(l, [...(by.get(l) ?? []), i]));
  const trainIdx: number[] = [];
  const testIdx: number[] = [];
  for (const key of [...by.keys()].sort()) {
    const idx = shuffle(by.get(key)!, rng);
    let nTest = Math.round(idx.length * testRatio);
    if (idx.length >= 2) nTest = Math.min(Math.max(nTest, 1), idx.length - 1);
    else nTest = 0;
    testIdx.push(...idx.slice(0, nTest));
    trainIdx.push(...idx.slice(nTest));
  }
  return { trainIdx: trainIdx.sort((a, b) => a - b), testIdx: testIdx.sort((a, b) => a - b) };
}

export interface TrainConfig {
  model: ModelType;
  features: FeatureType;
  testRatio: number;
  seed: number;
  removeStopWords: boolean;
  ngramMax: number;
  hyper: { alpha?: number; lr?: number; epochs?: number; l2?: number; lambda?: number; k?: number; maxDepth?: number };
}

export interface TrainedPipeline {
  config: TrainConfig;
  labels: string[];
  vectorizer: CountVectorizer | TfidfVectorizer;
  model: Classifier;
  split: SplitResult;
  report: ClassificationReport;
  confusion: ConfusionMatrix;
  trainTimeMs: number;
  inferenceTimeMs: number;
  testPredictions: Array<{ text: string; actual: string; predicted: string }>;
  vocabularySize: number;
}

export function makeVectorizer(cfg: Pick<TrainConfig, 'features' | 'removeStopWords' | 'ngramMax'>) {
  const base = { removeStopWords: cfg.removeStopWords, ngramMin: 1, ngramMax: cfg.ngramMax, maxFeatures: 3000 };
  return cfg.features === 'tfidf' ? new TfidfVectorizer({ ...base }) : new CountVectorizer({ ...base, binary: cfg.features === 'binary' });
}

export function makeModel(type: ModelType, labels: string[], hyper: TrainConfig['hyper'], seed: number): Classifier {
  switch (type) {
    case 'naive-bayes': return new MultinomialNB(labels, hyper.alpha ?? 1);
    case 'logistic-regression': return new SoftmaxRegression(labels, hyper.lr ?? 0.5, hyper.epochs ?? 200, hyper.l2 ?? 1e-3);
    case 'svm': return new LinearSVM(labels, hyper.lambda ?? 0.01, hyper.epochs ?? 30, seed);
    case 'knn': return new KNN(labels, hyper.k ?? 3);
    case 'decision-tree': return new DecisionTree(labels, hyper.maxDepth ?? 6);
  }
}

const now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now());

/** Fit vectorizer + model on the training split only, evaluate on the held-out split. */
export function trainAndEvaluate(texts: string[], labelsRaw: string[], cfg: TrainConfig): TrainedPipeline {
  if (texts.length !== labelsRaw.length) throw new Error('Texts and labels differ in length');
  const labels = [...new Set(labelsRaw)].sort();
  if (labels.length < 2) throw new Error('Need at least two classes');
  const split = stratifiedSplit(labelsRaw, cfg.testRatio, cfg.seed);
  if (split.trainIdx.length < 2 || split.testIdx.length < 1) throw new Error('Insufficient training samples: add more data or change the split.');
  const trainTexts = split.trainIdx.map((i) => texts[i]);
  const y = split.trainIdx.map((i) => labels.indexOf(labelsRaw[i]));
  const t0 = now();
  const vectorizer = makeVectorizer(cfg).fit(trainTexts);
  const Xtr = vectorizer.transform(trainTexts);
  if ((Xtr[0]?.length ?? 0) === 0) throw new Error('Empty vocabulary after preprocessing — the training texts contain no usable words.');
  const model = makeModel(cfg.model, labels, cfg.hyper, cfg.seed);
  model.fit(Xtr, y);
  const trainTimeMs = now() - t0;
  const t1 = now();
  const testPredictions = split.testIdx.map((i) => ({ text: texts[i], actual: labelsRaw[i], predicted: labels[argmax(model.predictScores(vectorizer.transformOne(texts[i])))] }));
  const inferenceTimeMs = now() - t1;
  const confusion = confusionMatrix(testPredictions.map((p) => p.actual), testPredictions.map((p) => p.predicted), labels);
  return { config: cfg, labels, vectorizer, model, split, report: classificationReport(confusion), confusion, trainTimeMs, inferenceTimeMs, testPredictions, vocabularySize: vectorizer.vocabulary.length };
}

export function predict(p: TrainedPipeline, text: string): { label: string; scores: number[] } {
  const scores = p.model.predictScores(p.vectorizer.transformOne(text));
  return { label: p.labels[argmax(scores)], scores };
}

/* ------------------------ Naive Bayes Theater ------------------------ */

export interface NBState {
  docs: Array<{ text: string; label: string }>;
  vocabulary: string[];
  counts?: Record<string, number[]>;
  priors?: Record<string, number>;
  likelihoods?: Record<string, Record<string, number>>;
  queryTerms?: string[];
  logScores?: Record<string, number>;
  posteriors?: Record<string, number>;
  predicted?: string;
  activeTerm?: string;
}

export function naiveBayesTrace(docs: Array<{ text: string; label: string }>, query: string, alpha = 1): Trace<NBState> {
  const t = makeTracer<NBState>();
  const labels = [...new Set(docs.map((d) => d.label))].sort();
  const cv = new CountVectorizer().fit(docs.map((d) => d.text));
  const vocab = cv.vocabulary;
  t.push({ title: 'Training documents', current: { docs, vocabulary: [] }, explanation: `${docs.length} labelled documents in ${labels.length} classes.`, codeLine: 1, activeComponents: ['docs'] });
  const counts: Record<string, number[]> = {};
  for (const l of labels) counts[l] = new Array(vocab.length).fill(0);
  docs.forEach((d) => cv.transformOne(d.text).forEach((c, j) => (counts[d.label][j] += c)));
  t.push({ title: 'Word frequencies per class', current: { docs, vocabulary: vocab, counts }, explanation: 'Count how often each vocabulary word appears in the documents of each class.', codeLine: 2, activeComponents: ['counts'] });
  const priors: Record<string, number> = {};
  for (const l of labels) priors[l] = docs.filter((d) => d.label === l).length / docs.length;
  t.push({ title: 'Class priors P(c)', current: { docs, vocabulary: vocab, counts, priors }, operation: labels.map((l) => `P(${l}) = ${docs.filter((d) => d.label === l).length}/${docs.length}`).join(', '), explanation: 'Prior = fraction of training documents in each class.', codeLine: 3, activeComponents: ['priors'] });
  const likelihoods: Record<string, Record<string, number>> = {};
  const V = vocab.length;
  for (const l of labels) {
    const total = counts[l].reduce((a, b) => a + b, 0);
    likelihoods[l] = Object.fromEntries(vocab.map((w, j) => [w, (counts[l][j] + alpha) / (total + alpha * V)]));
  }
  t.push({ title: 'Conditional probabilities P(w|c)', current: { docs, vocabulary: vocab, counts, priors, likelihoods }, operation: `P(w|c) = (count(w,c) + ${alpha}) / (Σ count(·,c) + ${alpha}·${V})`, explanation: 'Laplace smoothing ensures unseen words do not zero out the whole product.', codeLine: 4, activeComponents: ['likelihood'] });
  const qTerms = cv.analyze(query);
  const known = qTerms.filter((w) => vocab.includes(w));
  const logScores: Record<string, number> = {};
  for (const l of labels) logScores[l] = Math.log(priors[l]);
  t.push({ title: 'Query', current: { docs, vocabulary: vocab, counts, priors, likelihoods, queryTerms: qTerms, logScores: { ...logScores } }, explanation: `Query terms: ${qTerms.join(', ') || '(none)'}. ${qTerms.length - known.length} unknown word(s) are ignored because they are not in the training vocabulary.`, codeLine: 5 });
  for (const w of known) {
    for (const l of labels) logScores[l] += Math.log(likelihoods[l][w]);
    t.push({
      title: `Add log P(“${w}”|c)`,
      current: { docs, vocabulary: vocab, counts, priors, likelihoods, queryTerms: qTerms, logScores: { ...logScores }, activeTerm: w },
      operation: labels.map((l) => `log P(${w}|${l}) = ${Math.log(likelihoods[l][w]).toFixed(3)}`).join('; '),
      explanation: 'Sums of log-probabilities replace products of tiny probabilities, preventing numerical underflow.',
      codeLine: 6,
      activeTokens: [w],
    });
  }
  const lse = logSumExp(Object.values(logScores));
  const posteriors = Object.fromEntries(labels.map((l) => [l, Math.exp(logScores[l] - lse)]));
  const predicted = labels.reduce((a, b) => (logScores[b] > logScores[a] ? b : a));
  t.push({
    title: `Predict “${predicted}”`,
    current: { docs, vocabulary: vocab, counts, priors, likelihoods, queryTerms: qTerms, logScores, posteriors, predicted },
    operation: 'P(c|d) = exp(score_c − logsumexp(scores))',
    decision: `argmax_c → ${predicted}`,
    explanation: 'Normalizing the log scores (log-sum-exp) gives posterior probabilities under the model\'s independence assumption — they are often over-confident.',
    output: predicted,
    codeLine: 7,
  });
  return t.steps;
}
