import { describe, expect, it } from 'vitest';
import { expandContractions, lemmatize, porterStem, runPreprocessing, simpleTokenize, removePunctuation, removeHtml, handleEmoji } from './index';

describe('Porter stemmer', () => {
  it.each([
    ['caresses', 'caress'], ['ponies', 'poni'], ['cats', 'cat'], ['feed', 'feed'], ['agreed', 'agre'],
    ['plastered', 'plaster'], ['motoring', 'motor'], ['sing', 'sing'], ['conflated', 'conflat'], ['troubled', 'troubl'],
    ['sized', 'size'], ['hopping', 'hop'], ['falling', 'fall'], ['filing', 'file'], ['happy', 'happi'],
    ['relational', 'relat'], ['conditional', 'condit'], ['hopefulness', 'hope'],
    ['electrical', 'electr'], ['adjustment', 'adjust'], ['adoption', 'adopt'], ['controlling', 'control'], ['studies', 'studi'],
    ['studying', 'studi'], ['running', 'run'], ['processing', 'process'],
  ])('%s → %s', (w, s) => expect(porterStem(w)).toBe(s));
  it('leaves short and non-alpha words', () => {
    expect(porterStem('is')).toBe('is');
    expect(porterStem('42')).toBe('42');
  });
});

describe('lemmatizer', () => {
  it.each([
    ['studies', 'study'], ['running', 'run'], ['was', 'be'], ['children', 'child'], ['better', 'good'],
    ['studying', 'study'], ['cats', 'cat'], ['boxes', 'box'], ['tried', 'try'], ['students', 'student'],
  ])('%s → %s', (w, l) => expect(lemmatize(w).lemma).toBe(l));
  it('returns unknown words unchanged', () => expect(lemmatize('xyzzy').method).toBe('unchanged'));
});

describe('text ops', () => {
  it('expands contractions', () => {
    expect(expandContractions("I don't know, it's fine")).toBe('I do not know, it is fine');
    expect(expandContractions("Can't stop")).toBe('Cannot stop');
    expect(expandContractions("the student's book")).toBe("the student's book");
  });
  it('tokenizes Unicode including Tamil', () => {
    expect(simpleTokenize('வணக்கம் உலகம்!')).toEqual(['வணக்கம்', 'உலகம்', '!']);
    expect(simpleTokenize('')).toEqual([]);
  });
  it('keeps placeholders when removing punctuation', () => {
    expect(removePunctuation('see <url> now!').trim()).toBe('see <url> now');
  });
  it('removes html', () => expect(removeHtml('<p>Hi &amp; bye</p>').trim()).toBe('Hi & bye'));
  it('tags emoji', () => expect(handleEmoji('great 👍')).toContain('<emoji:thumbs_up>'));
});

describe('pipeline', () => {
  it('matches the spec example', () => {
    const { final, trace } = runPreprocessing('The students are studying Natural Language Processing!', {
      ops: ['lowercase', 'punctuation', 'whitespace', 'tokenize', 'stopwords'],
    });
    expect(final.tokens).toEqual(['students', 'studying', 'natural', 'language', 'processing']);
    expect(trace[0].title).toBe('Raw Text');
    expect(trace.at(-1)?.title).toBe('Output');
    trace.forEach((s, i) => expect(s.step).toBe(i));
  });
  it('handles empty text', () => {
    const { final } = runPreprocessing('', { ops: ['lowercase', 'tokenize', 'stopwords'] });
    expect(final.tokens).toEqual([]);
  });
  it('keeps negations if requested', () => {
    const { final } = runPreprocessing('this is not good', { ops: ['tokenize', 'stopwords'], keepNegations: true });
    expect(final.tokens).toEqual(['not', 'good']);
  });
});
