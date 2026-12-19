import { MultinomialNB, SoftmaxRegression, LinearSVM, KNN, type TrainedPipeline } from './index';
import { argmax } from '../../utils/math';
import { TfidfVectorizer } from '../vectorization';

export interface TermContribution {
  term: string;
  value: number; // feature value in the document
  contribution: number; // signed push towards the predicted class
}

export interface Explanation {
  predicted: string;
  scores: Array<{ label: string; score: number }>;
  scoreKind: string;
  contributions: TermContribution[];
  method: string;
  neighbours?: Array<{ text: string; label: string; similarity: number }>;
  unknownTerms: string[];
}

/**
 * Faithful, model-specific explanation of one prediction (no approximation such as LIME):
 * - NB: x_i · (log P(w_i|ĉ) − mean_{c≠ĉ} log P(w_i|c))
 * - LR / SVM: x_i · (W[ĉ][i] − mean_{c≠ĉ} W[c][i])
 * - KNN: the neighbours that voted
 * - Decision tree: no per-term contributions (the decision path is the explanation)
 */
export function explainPrediction(p: TrainedPipeline, text: string, trainTexts?: string[]): Explanation {
  const x = p.vectorizer.transformOne(text);
  const scores = p.model.predictScores(x);
  const c = argmax(scores);
  const labels = p.labels;
  const others = labels.map((_, i) => i).filter((i) => i !== c);
  const vocab = p.vectorizer.vocabulary;
  const counter = p.vectorizer instanceof TfidfVectorizer ? p.vectorizer.counter : p.vectorizer;
  const analyzed = counter.analyze(text);
  const unknownTerms = [...new Set(analyzed.filter((t) => !vocab.includes(t)))];
  const contributions: TermContribution[] = [];
  let method = '';
  let scoreKind = 'score';
  let neighbours: Explanation['neighbours'];
  const m = p.model;
  const diff = (row: (k: number) => number[], i: number) => row(c)[i] - (others.length ? others.reduce((a, k) => a + row(k)[i], 0) / others.length : 0);
  if (m instanceof MultinomialNB) {
    method = 'Term count × (log P(term | predicted class) − average log P(term | other classes))';
    scoreKind = 'log P(c) + Σ log P(w|c)';
    x.forEach((v, i) => v && contributions.push({ term: vocab[i], value: v, contribution: v * diff((k) => m.logLikelihood[k], i) }));
  } else if (m instanceof SoftmaxRegression || m instanceof LinearSVM) {
    method = 'Feature value × (weight for predicted class − average weight for other classes)';
    scoreKind = m instanceof SoftmaxRegression ? 'softmax probability' : 'margin w·x + b';
    x.forEach((v, i) => v && contributions.push({ term: vocab[i], value: v, contribution: v * diff((k) => m.W[k], i) }));
  } else if (m instanceof KNN) {
    method = 'Majority vote of the k most cosine-similar training documents';
    scoreKind = 'vote share';
    const trainIdx = p.split.trainIdx;
    neighbours = m.neighbours(x).map((n) => ({ text: trainTexts ? trainTexts[trainIdx[n.i]] ?? '' : `training doc #${n.i}`, label: labels[n.label], similarity: n.sim }));
  } else {
    method = 'Decision trees split on single terms; the path from root to leaf is the explanation.';
    scoreKind = 'leaf class distribution';
  }
  contributions.sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));
  return { predicted: labels[c], scores: labels.map((l, i) => ({ label: l, score: scores[i] })), scoreKind, contributions, method, neighbours, unknownTerms };
}
