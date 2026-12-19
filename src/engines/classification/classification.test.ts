import { describe, expect, it } from 'vitest';
import { MultinomialNB, naiveBayesTrace, stratifiedSplit, trainAndEvaluate, type ModelType } from './index';
import { bleu, classificationReport, confusionMatrix, exactMatch, lcs, precisionAtK, recallAtK, reciprocalRank, rougeL, rougeN, tokenF1 } from '../evaluation';
import { SPAM_DATASET } from '../../datasets';

describe('metrics', () => {
  it('confusion matrix & report', () => {
    const cm = confusionMatrix(['a', 'a', 'b', 'b', 'b'], ['a', 'b', 'b', 'b', 'a']);
    expect(cm.matrix).toEqual([[1, 1], [1, 2]]);
    const r = classificationReport(cm);
    expect(r.accuracy).toBeCloseTo(3 / 5);
    expect(r.perClass[0].precision).toBeCloseTo(0.5);
    expect(r.perClass[1].recall).toBeCloseTo(2 / 3);
    expect(r.micro.f1).toBeCloseTo(r.accuracy); // single-label multiclass
  });
  it('rejects mismatched lengths and avoids division by zero', () => {
    expect(() => confusionMatrix(['a'], [])).toThrow();
    const r = classificationReport(confusionMatrix(['a', 'a'], ['a', 'a'], ['a', 'b']));
    expect(r.perClass[1].precision).toBe(0);
    expect(r.perClass[1].f1).toBe(0);
  });
  it('BLEU: perfect match = 1, disjoint = 0', () => {
    expect(bleu('the cat is on the mat', ['the cat is on the mat']).bleu).toBeCloseTo(1);
    expect(bleu('dogs bark', ['the cat is on the mat']).bleu).toBe(0);
  });
  it('BLEU clipping (Papineni example)', () => {
    const r = bleu('the the the the the the the', ['the cat is on the mat', 'there is a cat on the mat'], 1);
    expect(r.precisions[0].matched).toBe(2);
    expect(r.precisions[0].p).toBeCloseTo(2 / 7);
  });
  it('BLEU brevity penalty', () => {
    const r = bleu('the cat', ['the cat is on the mat'], 1);
    expect(r.brevityPenalty).toBeCloseTo(Math.exp(1 - 6 / 2));
  });
  it('ROUGE-1, ROUGE-2, ROUGE-L', () => {
    const r1 = rougeN('the cat was found under the bed', 'the cat was under the bed', 1);
    expect(r1.recall).toBeCloseTo(1);
    expect(r1.precision).toBeCloseTo(6 / 7);
    const r2 = rougeN('the cat was found under the bed', 'the cat was under the bed', 2);
    expect(r2.overlap).toBe(4);
    expect(rougeL('police killed the gunman', 'police kill the gunman').overlap).toBe(3);
    expect(lcs(['a', 'b', 'c'], ['a', 'c']).sequence).toEqual(['a', 'c']);
  });
  it('EM & token F1', () => {
    expect(exactMatch('The Eiffel Tower!', 'the eiffel tower')).toBe(true);
    expect(tokenF1('in 1889', '1889')).toBeCloseTo(2 / 3);
  });
  it('retrieval metrics', () => {
    const rel = new Set(['d2', 'd4']);
    expect(precisionAtK(['d1', 'd2', 'd3'], rel, 3)).toBeCloseTo(1 / 3);
    expect(recallAtK(['d1', 'd2', 'd3', 'd4'], rel, 4)).toBe(1);
    expect(reciprocalRank(['d1', 'd2'], rel)).toBe(0.5);
    expect(reciprocalRank(['d1'], rel)).toBe(0);
    expect(recallAtK([], new Set(), 3)).toBe(0);
  });
});

describe('naive bayes', () => {
  it('computes smoothed log probabilities (worked example)', () => {
    // Classic Jurafsky & Martin style example
    const nb = new MultinomialNB(['neg', 'pos'], 1);
    // vocab: [a, b]
    nb.fit([[2, 0], [0, 1], [1, 1]], [0, 1, 1]);
    // P(a|neg) = (2+1)/(2+2) = 0.75
    expect(Math.exp(nb.logLikelihood[0][0])).toBeCloseTo(0.75);
    // P(b|pos) = (2+1)/(3+2) = 0.6
    expect(Math.exp(nb.logLikelihood[1][1])).toBeCloseTo(0.6);
    expect(Math.exp(nb.logPrior[1])).toBeCloseTo(2 / 3);
  });
  it('trace predicts and posteriors sum to 1', () => {
    const tr = naiveBayesTrace([
      { text: 'win free money now', label: 'spam' },
      { text: 'free prize claim', label: 'spam' },
      { text: 'meeting at noon', label: 'ham' },
      { text: 'see you at lunch', label: 'ham' },
    ], 'claim your free money');
    const last = tr.at(-1)!;
    expect(last.output).toBe('spam');
    const post = Object.values(last.current.posteriors!);
    expect(post.reduce((a, b) => a + b)).toBeCloseTo(1);
  });
});

describe('training pipeline', () => {
  it('stratified split keeps every class in train', () => {
    const labels = ['a', 'a', 'a', 'b', 'b', 'b', 'c', 'c'];
    const s = stratifiedSplit(labels, 0.25, 1);
    expect(s.trainIdx.length + s.testIdx.length).toBe(8);
    for (const l of ['a', 'b', 'c']) expect(s.trainIdx.some((i) => labels[i] === l)).toBe(true);
    expect(new Set([...s.trainIdx, ...s.testIdx]).size).toBe(8);
  });
  it('knn predicts the label of the most similar training document', () => {
    const texts = ['free prize money now', 'win free cash prize', 'lunch meeting tomorrow', 'meeting notes for class', 'free money prize claim', 'class lunch tomorrow'];
    const labels = ['spam', 'spam', 'ham', 'ham', 'spam', 'ham'];
    const p = trainAndEvaluate(texts, labels, { model: 'knn', features: 'tfidf', testRatio: 0.34, seed: 2, removeStopWords: false, ngramMax: 1, hyper: { k: 1 } });
    expect(p.report.accuracy).toBe(1);
  });
  // KNN is excluded here: on very short messages many test items share no words with any training item (cosine = 0),
  // so KNN legitimately performs near chance — this is shown to students rather than hidden.
  it.each<ModelType>(['naive-bayes', 'logistic-regression', 'svm', 'decision-tree'])('%s trains on the spam dataset and beats chance', (model) => {
    const p = trainAndEvaluate(SPAM_DATASET.texts, SPAM_DATASET.labels, { model, features: model === 'naive-bayes' ? 'bow' : 'tfidf', testRatio: 0.3, seed: 3, removeStopWords: true, ngramMax: 1, hyper: {} });
    expect(p.report.accuracy).toBeGreaterThan(0.6);
    expect(p.testPredictions.length).toBe(p.split.testIdx.length);
  });
  it('fits vocabulary only on training data', () => {
    const texts = ['alpha beta', 'alpha gamma', 'delta epsilon', 'delta zeta', 'uniqueTestWord alpha', 'onlyintest delta'];
    const labels = ['x', 'x', 'y', 'y', 'x', 'y'];
    const p = trainAndEvaluate(texts, labels, { model: 'naive-bayes', features: 'bow', testRatio: 0.34, seed: 1, removeStopWords: false, ngramMax: 1, hyper: {} });
    const testWords = p.split.testIdx.flatMap((i) => texts[i].toLowerCase().split(' '));
    const trainWords = new Set(p.split.trainIdx.flatMap((i) => texts[i].toLowerCase().split(' ')));
    for (const w of testWords) if (!trainWords.has(w)) expect(p.vectorizer.vocabulary).not.toContain(w);
  });
  it('rejects single-class data', () => {
    expect(() => trainAndEvaluate(['a', 'b', 'c', 'd'], ['x', 'x', 'x', 'x'], { model: 'knn', features: 'bow', testRatio: 0.25, seed: 1, removeStopWords: false, ngramMax: 1, hyper: {} })).toThrow();
  });
});
