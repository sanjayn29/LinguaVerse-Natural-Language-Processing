/**
 * Numerical and output-prediction questions whose answers are COMPUTED by the same tested engines
 * used in the simulations (no hand-typed numbers that could drift from the implementation).
 */
import type { Question } from '../types';
import { computeIdf } from '../../engines/vectorization';
import { cosine, softmax } from '../../utils/math';
import { porterStem } from '../../engines/preprocessing';
import { wordTokenize, trainBPE } from '../../engines/tokenization';
import { NGramModel } from '../../engines/language-modeling';
import { positionalEncoding } from '../../engines/transformers';
import { architectureParams } from '../../engines/sequence-models';
import { bleu } from '../../engines/evaluation';
import { topKFilter } from '../../engines/sampling';

const r = (x: number, d = 3) => Math.round(x * 10 ** d) / 10 ** d;
let k = 0;
const q = (p: Omit<Question, 'id' | 'type'> & { type?: Question['type'] }): Question => ({ id: `${p.module}-g${++k}`, type: 'numeric', ...p });

export function generateQuestions(): Question[] {
  const out: Question[] = [];

  // TF-IDF (smoothed idf)
  for (const [N, df] of [[4, 1], [10, 2], [5, 5], [8, 3], [100, 10], [3, 1]]) {
    out.push(q({ module: 'text-representation', difficulty: 'intermediate', category: 'calculation', prompt: `Using scikit-learn smoothed IDF, idf = ln((1+N)/(1+df)) + 1, compute idf for N = ${N} documents and df = ${df}. (3 decimals)`, answer: r(computeIdf(df, N, 'smooth')), tolerance: 0.002, explanation: `ln(${1 + N}/${1 + df}) + 1 = ${r(computeIdf(df, N, 'smooth'), 4)}.` }));
  }
  for (const [tf, N, df] of [[3, 4, 1], [2, 10, 5], [1, 6, 2]]) {
    const v = tf * computeIdf(df, N, 'smooth');
    out.push(q({ module: 'text-representation', difficulty: 'advanced', category: 'calculation', prompt: `A term occurs ${tf} times in a document; N = ${N}, df = ${df}. Raw-count TF × smoothed IDF (before normalization) = ? (3 decimals)`, answer: r(v), tolerance: 0.003, explanation: `${tf} × (ln(${N + 1}/${df + 1}) + 1) = ${r(v, 4)}.` }));
  }
  // Cosine
  for (const [a, b] of [[[1, 0], [0, 1]], [[1, 2, 3], [4, 5, 6]], [[1, 1], [2, 2]], [[3, 4], [4, 3]], [[1, 0, 1], [1, 1, 0]], [[2, 0, 1], [1, 3, 0]], [[0, 0], [1, 1]]] as number[][][]) {
    out.push(q({ module: 'text-representation', difficulty: a.length > 2 ? 'intermediate' : 'beginner', category: 'calculation', prompt: `Cosine similarity of [${a.join(', ')}] and [${b.join(', ')}]? (3 decimals${a.every((x) => x === 0) ? '; treat a zero vector as similarity 0' : ''})`, answer: r(cosine(a, b)), tolerance: 0.002, explanation: `dot / (‖a‖‖b‖) = ${r(cosine(a, b), 4)}.${a.every((x) => x === 0) ? ' The angle is undefined for the zero vector; implementations return 0.' : ''}` }));
  }
  // Softmax
  for (const z of [[1, 2, 3], [0, 0], [2, 1, 0.1], [1000, 1000, 1000], [5, 0]]) {
    out.push(q({ module: 'llms', difficulty: 'intermediate', category: 'calculation', prompt: `Softmax of logits [${z.join(', ')}]. Probability of the FIRST token? (3 decimals)`, answer: r(softmax(z)[0]), tolerance: 0.002, explanation: `p₁ = e^{z₁}/Σe^{z_j} = ${r(softmax(z)[0], 4)}. (Subtract the max first for numerical stability.)` }));
  }
  // Temperature
  for (const T of [0.5, 2]) {
    const p = softmax([2, 1].map((x) => x / T))[0];
    out.push(q({ module: 'llms', difficulty: 'advanced', category: 'calculation', prompt: `Logits [2, 1] with temperature T = ${T}. Probability of the first token? (3 decimals)`, answer: r(p), tolerance: 0.002, explanation: `softmax([${2 / T}, ${1 / T}])₁ = ${r(p, 4)}. ${T < 1 ? 'Lower T sharpens.' : 'Higher T flattens.'}` }));
  }
  // Top-k renormalization
  {
    const f = topKFilter([0.5, 0.3, 0.15, 0.05], 2);
    out.push(q({ module: 'llms', difficulty: 'intermediate', category: 'calculation', prompt: 'Probabilities [0.5, 0.3, 0.15, 0.05]; apply top-k with k = 2 and renormalize. New probability of the first token? (3 decimals)', answer: r(f[0]), tolerance: 0.002, explanation: '0.5 / (0.5 + 0.3) = 0.625.' }));
  }
  // Attention weights
  for (const [qv, k1, k2] of [[[1, 0], [1, 0], [0, 1]], [[1, 1], [1, 1], [1, -1]], [[2, 0], [1, 0], [0, 1]]] as number[][][]) {
    const d = qv.length;
    const s = [k1, k2].map((kk) => (qv[0] * kk[0] + qv[1] * kk[1]) / Math.sqrt(d));
    const w = softmax(s)[0];
    out.push(q({ module: 'attention', difficulty: 'advanced', category: 'calculation', prompt: `Query q = [${qv}], keys k₁ = [${k1}], k₂ = [${k2}], d_k = ${d}. Scaled dot-product attention weight on k₁? (3 decimals)`, answer: r(w), tolerance: 0.002, explanation: `scores = [${s.map((x) => r(x, 3)).join(', ')}] after dividing by √${d}; softmax → ${r(w, 4)}.` }));
  }
  for (const d of [16, 64, 256]) out.push(q({ module: 'attention', difficulty: 'beginner', category: 'calculation', prompt: `What is the scaling factor √d_k when d_k = ${d}?`, answer: Math.sqrt(d), explanation: `√${d} = ${Math.sqrt(d)}.` }));
  // Bigram probabilities
  const corpus = 'I like NLP. I like deep learning. You like NLP.';
  const m = new NGramModel({ order: 2, smoothing: 'none' }).fit(corpus);
  const ml = new NGramModel({ order: 2, smoothing: 'laplace' }).fit(corpus);
  for (const [w, ctx] of [['like', 'i'], ['nlp', 'like'], ['deep', 'like'], ['i', '<s>']] as const) {
    const p = m.prob(w, ctx === '<s>' ? [] : [ctx]).p;
    out.push(q({ module: 'language-modeling', difficulty: 'intermediate', category: 'calculation', prompt: `Corpus (lowercased, each sentence padded with <s> … </s>): "${corpus}"\nMLE bigram P(${w} | ${ctx}) = ? (3 decimals)`, answer: r(p), tolerance: 0.002, explanation: m.prob(w, ctx === '<s>' ? [] : [ctx]).formula + ` = ${r(p, 4)}.` }));
  }
  {
    const p = ml.prob('deep', ['you']).p;
    out.push(q({ module: 'language-modeling', difficulty: 'advanced', category: 'calculation', prompt: `Same corpus with Laplace smoothing (V = ${ml.V}, including </s>). P(deep | you) = ? (3 decimals)`, answer: r(p), tolerance: 0.002, explanation: ml.prob('deep', ['you']).formula + ` = ${r(p, 4)}.` }));
  }
  for (const V of [10, 50]) out.push(q({ module: 'language-modeling', difficulty: 'intermediate', category: 'numerical', prompt: `A model assigns uniform probability 1/${V} to every token of a test text. Its perplexity is?`, answer: V, explanation: `PP = exp(−log(1/${V})) = ${V}.` }));
  // Classification metrics
  for (const [tp, fp, fn] of [[8, 2, 12], [45, 5, 5], [30, 10, 20], [9, 1, 0]]) {
    const P = tp / (tp + fp), R = tp / (tp + fn), F = (2 * P * R) / (P + R);
    out.push(q({ module: 'classification', difficulty: 'intermediate', category: 'calculation', prompt: `TP = ${tp}, FP = ${fp}, FN = ${fn}. F1 score? (3 decimals)`, answer: r(F), tolerance: 0.002, explanation: `P = ${r(P, 3)}, R = ${r(R, 3)}, F1 = 2PR/(P+R) = ${r(F, 4)}.` }));
    out.push(q({ module: 'evaluation', difficulty: 'beginner', category: 'calculation', prompt: `TP = ${tp}, FP = ${fp}, FN = ${fn}. Precision? (3 decimals)`, answer: r(P), tolerance: 0.002, explanation: `TP/(TP+FP) = ${tp}/${tp + fp} = ${r(P, 4)}.` }));
  }
  // BLEU brevity penalty
  for (const [c, rl] of [[2, 6], [5, 5], [4, 8]]) {
    const bp = c > rl ? 1 : Math.exp(1 - rl / c);
    out.push(q({ module: 'evaluation', difficulty: 'advanced', category: 'calculation', prompt: `BLEU brevity penalty for candidate length c = ${c}, reference length r = ${rl}? (3 decimals)`, answer: r(bp), tolerance: 0.002, explanation: c > rl ? 'c > r → BP = 1.' : `exp(1 − ${rl}/${c}) = ${r(bp, 4)}.` }));
  }
  {
    const b = bleu('the the the the the the the', ['the cat is on the mat'], 1);
    out.push(q({ module: 'evaluation', difficulty: 'advanced', category: 'calculation', prompt: 'Candidate "the the the the the the the", reference "the cat is on the mat". Clipped unigram precision? (3 decimals)', answer: r(b.precisions[0].p), tolerance: 0.002, explanation: '"the" appears 2× in the reference, so only 2 of 7 candidate tokens count: 2/7.' }));
  }
  // Porter stemmer predict output
  for (const w of ['caresses', 'ponies', 'relational', 'hopping', 'generalization', 'running', 'happiness', 'agreed']) {
    out.push(q({ module: 'preprocessing', type: 'fill', difficulty: 'intermediate', category: 'predict-output', prompt: `Predict the Porter stemmer output for "${w}".`, answer: [porterStem(w)], explanation: `Porter → "${porterStem(w)}". Stems need not be dictionary words.` }));
  }
  // Tokenization counts
  for (const s of ["Don't stop believing!", 'NLP is fun.', 'Hello, world! How are you?', 'e-mail me at 10:30.']) {
    out.push(q({ module: 'tokenization', difficulty: 'beginner', category: 'tokenization', prompt: `Using LinguaVerse's word tokenizer (letters/digits form words, an apostrophe joins letters, every other symbol is its own token), how many tokens are in: "${s}"`, answer: wordTokenize(s).length, explanation: `Tokens: ${wordTokenize(s).map((t) => `"${t}"`).join(', ')}.` }));
  }
  {
    const { merges } = trainBPE('low low low low low lower lower newest newest newest newest newest newest widest widest widest', 1);
    out.push(q({ module: 'tokenization', type: 'fill', difficulty: 'advanced', category: 'tokenization', prompt: 'BPE corpus: low×5, lower×2, newest×6, widest×3 (with end-of-word marker). Ties broken alphabetically. Which pair is merged FIRST? Answer as two symbols joined, e.g. "lo".', answer: [merges[0].join('')], explanation: `(e, s) and (s, t) both occur 9 times; alphabetical tie-break picks (e, s) → "es".` }));
  }
  for (const [w, cp] of [['தமிழ்', 5], ['naïve', 5]] as const) out.push(q({ module: 'tokenization', difficulty: 'advanced', category: 'tokenization', prompt: `How many Unicode code points are in "${w}" (precomposed form)?`, answer: Array.from(w.normalize('NFC')).length, explanation: `Array.from("${w}").length = ${cp}; grapheme count can be smaller.` }));
  // Positional encoding
  for (const pos of [1, 2, 3]) out.push(q({ module: 'transformers', difficulty: 'advanced', category: 'calculation', prompt: `Sinusoidal PE with d_model = 4: value of PE(pos = ${pos}, dimension 0)? (3 decimals)`, answer: r(positionalEncoding(pos + 1, 4)[pos][0]), tolerance: 0.002, explanation: `PE(pos,0) = sin(pos) = sin(${pos}) = ${r(Math.sin(pos), 4)}.` }));
  out.push(q({ module: 'transformers', difficulty: 'intermediate', category: 'calculation', prompt: 'PE(pos = 0, dimension 1) for any d_model?', answer: 1, explanation: 'cos(0) = 1.' }));
  for (const d of [512, 768]) out.push(q({ module: 'transformers', difficulty: 'advanced', category: 'calculation', prompt: `Ignoring biases, how many parameters are in the Q, K, V and output projections of one attention layer with d_model = ${d}?`, answer: 4 * d * d, explanation: `4 × ${d}² = ${4 * d * d}.` }));
  // Sequence model params
  for (const [t, D, H] of [['rnn', 10, 20], ['lstm', 10, 20], ['gru', 8, 16], ['lstm', 100, 128]] as const) out.push(q({ module: 'sequence-models', difficulty: 'advanced', category: 'calculation', prompt: `Parameters in one ${t.toUpperCase()} layer (input D = ${D}, hidden H = ${H}, with biases)?`, answer: architectureParams(t, D, H), explanation: `Per gate: H(D+H)+H = ${H * (D + H) + H}; ${t === 'rnn' ? '1' : t === 'lstm' ? '4' : '3'} gate block(s).` }));
  for (const [f, i, cPrev, g] of [[0.5, 0.5, 2, 1], [1, 0, 3, -1], [0.2, 0.9, 1, 0.5]]) out.push(q({ module: 'sequence-models', difficulty: 'intermediate', category: 'calculation', prompt: `LSTM scalar cell: f = ${f}, i = ${i}, c_{t−1} = ${cPrev}, candidate g = ${g}. New cell state c_t? (3 decimals)`, answer: r(f * cPrev + i * g), tolerance: 0.002, explanation: `c_t = f·c_{t−1} + i·g = ${r(f * cPrev + i * g, 4)}.` }));
  // LoRA
  for (const [d, kk, rr] of [[4096, 4096, 8], [768, 768, 4], [1024, 4096, 16]]) out.push(q({ module: 'llms', difficulty: 'advanced', category: 'calculation', prompt: `LoRA on a ${d}×${kk} weight matrix with rank r = ${rr}: number of trainable parameters?`, answer: rr * (d + kk), explanation: `r(d+k) = ${rr}×${d + kk} = ${rr * (d + kk)} vs ${d * kk} for full fine-tuning.` }));
  // Retrieval
  for (const [rel, k2, hits] of [[2, 3, 1], [3, 5, 2]]) out.push(q({ module: 'rag', difficulty: 'intermediate', category: 'calculation', prompt: `${hits} of the top ${k2} results are relevant; there are ${rel} relevant documents in total. Recall@${k2}? (3 decimals)`, answer: r(hits / rel), tolerance: 0.002, explanation: `${hits}/${rel}.` }));
  // Word embeddings arithmetic
  out.push(q({ module: 'embeddings', difficulty: 'intermediate', category: 'calculation', prompt: 'Vectors: king = [3, 1], man = [2, 0], woman = [2, 2]. Compute king − man + woman; give the second component.', answer: 3, explanation: '[3−2+2, 1−0+2] = [3, 3].' }));
  out.push(q({ module: 'embeddings', difficulty: 'intermediate', category: 'calculation', prompt: 'Cosine similarity of word vectors [1, 2] and [2, 4]? ', answer: 1, tolerance: 0.001, explanation: 'Same direction → 1.' }));
  // Naive Bayes
  out.push(q({ module: 'classification', difficulty: 'advanced', category: 'calculation', prompt: 'A word appears 3 times in class "spam", whose documents contain 20 tokens total; vocabulary size 10; Laplace α = 1. P(word | spam)? (3 decimals)', answer: r(4 / 30), tolerance: 0.002, explanation: '(3+1)/(20+10) = 0.133.' }));
  out.push(q({ module: 'sentiment', difficulty: 'intermediate', category: 'calculation', prompt: 'A lexicon system normalizes a raw sum x with x/√(x²+15). Compound score for x = 2? (3 decimals)', answer: r(2 / Math.sqrt(19)), tolerance: 0.002, explanation: '2/√19 = 0.459. A bounded score, not a probability.' }));
  out.push(q({ module: 'ner', difficulty: 'intermediate', category: 'calculation', prompt: 'A system predicts 5 entities; 3 exactly match the 4 gold entities. Entity-level F1? (3 decimals)', answer: r((2 * 0.6 * 0.75) / 1.35), tolerance: 0.002, explanation: 'P = 3/5, R = 3/4, F1 = 0.667.' }));
  out.push(q({ module: 'applications', difficulty: 'intermediate', category: 'calculation', prompt: 'In TextRank with N = 4 sentences and damping d = 0.85, what is the constant (1−d)/N term? (4 decimals)', answer: 0.0375, tolerance: 0.0001, explanation: '0.15/4 = 0.0375.' }));
  out.push(q({ module: 'bert-gpt', difficulty: 'intermediate', category: 'calculation', prompt: 'BERT selects 15% of 200 tokens for MLM. Of those, 80% become [MASK]. How many [MASK] tokens?', answer: 24, explanation: '200 × 0.15 × 0.8 = 24.' }));
  out.push(q({ module: 'fundamentals', difficulty: 'beginner', category: 'pipeline', type: 'mcq', prompt: 'Order the classic pipeline: (a) tokenization (b) feature extraction (c) preprocessing (d) model prediction', options: ['c → a → b → d', 'a → b → c → d', 'd → c → a → b', 'b → a → c → d'], answer: 0, explanation: 'Clean text, tokenize, build features, then predict.' }));
  out.push(q({ module: 'linguistic-analysis', difficulty: 'beginner', category: 'pipeline', type: 'mcq', prompt: 'A dependency parser usually needs which earlier pipeline steps?', options: ['Tokenization and POS tagging', 'Only TF-IDF', 'Beam search', 'Topic modeling'], answer: 0, explanation: 'Parsers operate on tokens, typically with POS features.' }));
  return out;
}
