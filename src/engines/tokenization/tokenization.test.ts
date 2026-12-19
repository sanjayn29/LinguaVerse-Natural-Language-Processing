import { describe, expect, it } from 'vitest';
import {
  bpeEncodeWord, buildVocabulary, byteTokenize, charTokenize, encodeWithVocab, sentenceTokenize, trainBPE, trainUnigram,
  trainWordPiece, unigramSegment, wordPieceEncodeWord, wordTokenize, END_OF_WORD,
} from './index';

describe('basic tokenizers', () => {
  it('splits sentences, respecting abbreviations', () => {
    expect(sentenceTokenize('Dr. Rao teaches NLP. Students love it! Do you?')).toEqual(['Dr. Rao teaches NLP.', 'Students love it!', 'Do you?']);
    expect(sentenceTokenize('')).toEqual([]);
  });
  it('splits words and punctuation', () => {
    expect(wordTokenize("Hello, world!")).toEqual(['Hello', ',', 'world', '!']);
  });
  it('uses grapheme clusters for Tamil', () => {
    // "தமிழ்" = த + மி + ழ் → 3 graphemes, 5 code points
    expect(charTokenize('தமிழ்').length).toBe(3);
    expect(Array.from('தமிழ்').length).toBe(5);
  });
  it('produces UTF-8 bytes', () => {
    expect(byteTokenize('a')).toEqual([97]);
    expect(byteTokenize('த').length).toBe(3);
  });
  it('builds vocab with specials and maps unknown words to [UNK]', () => {
    const v = buildVocabulary(['a', 'b', 'a']);
    expect(v.idToToken.slice(0, 5)).toEqual(['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]']);
    expect(v.idToToken[5]).toBe('a');
    expect(encodeWithVocab(['a', 'zzz'], v)).toEqual([5, 1]);
  });
});

describe('BPE', () => {
  const corpus = 'low low low low low lower lower newest newest newest newest newest newest widest widest widest';
  it('learns the classic first merges', () => {
    const { merges } = trainBPE(corpus, 4);
    // counts: (e,s)=9, (s,t)=9, (w,e)=8 ... ; tie (e,s)/(s,t) broken alphabetically → e+s first
    expect(merges[0]).toEqual(['e', 's']);
    expect(merges[1]).toEqual(['es', 't']);
    expect(merges[2]).toEqual(['est', END_OF_WORD]);
  });
  it('encodes unseen words with learned merges', () => {
    const { merges } = trainBPE(corpus, 10);
    const pieces = bpeEncodeWord('lowest', merges);
    expect(pieces.join('')).toBe('lowest' + END_OF_WORD);
    expect(pieces.length).toBeLessThan(7);
  });
  it('handles empty corpus', () => {
    const { merges, trace } = trainBPE('', 5);
    expect(merges).toEqual([]);
    expect(trace.length).toBeGreaterThan(0);
  });
  it('produces sequential trace steps', () => {
    const { trace } = trainBPE(corpus, 3);
    trace.forEach((s, i) => expect(s.step).toBe(i));
  });
});

describe('WordPiece', () => {
  it('greedy longest match with ## continuation', () => {
    const vocab = new Set(['un', '##aff', '##able', 'aff', '##a']);
    expect(wordPieceEncodeWord('unaffable', vocab)).toEqual(['un', '##aff', '##able']);
    expect(wordPieceEncodeWord('xyz', vocab)).toEqual(['[UNK]']);
  });
  it('trains a vocabulary containing all initial characters', () => {
    const { vocab } = trainWordPiece('hug hug hugs pug pun bun', 5);
    expect(vocab).toContain('h');
    expect(vocab).toContain('##u');
  });
});

describe('Unigram', () => {
  it('Viterbi segmentation reconstructs the word', () => {
    const lp = trainUnigram('playing played player plays playful replay');
    const { pieces, logProb } = unigramSegment('playing', lp);
    expect(pieces.join('')).toBe('playing');
    expect(Number.isFinite(logProb)).toBe(true);
  });
});
